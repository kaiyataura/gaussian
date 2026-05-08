import numpy as np
from molecule import Molecule
from gaussian import ContractedGaussian
from abc import ABC, abstractmethod

class QuantumMethod(ABC):
    @abstractmethod
    def setup(self, molecule: Molecule, bases: list[ContractedGaussian]):
        pass

    @abstractmethod
    def build_fock(self, P: np.ndarray, H_core: np.ndarray, ERI: np.ndarray) -> tuple[np.ndarray, float]:
        pass

class HartreeFock(QuantumMethod):
    def setup(self, molecule: Molecule, bases: list[ContractedGaussian]):
        pass
    
    def build_fock(self, P: np.ndarray, H_core: np.ndarray, ERI: np.ndarray) -> tuple[np.ndarray, float]:
        J = np.einsum('pqrs,rs->pq', ERI, P, optimize=True)
        K = 0.5 * np.einsum('prqs,rs->pq', ERI, P, optimize=True) 
        F = H_core + J - K
        E_elec = 0.5 * (P * (H_core + F)).sum()
        return F, E_elec

class CartesianKohnShamDFT(QuantumMethod):
    def __init__(self, padding: float = 4.0, spacing: float = 0.05):
        self.padding = padding
        self.spacing = spacing
        
        self.ampls = None
        self.weight = None
        self.Cx = -(3.0 / np.pi) ** (1.0 / 3.0)

    def setup(self, molecule: Molecule, bases: list[ContractedGaussian]):
        coords = np.array([coord for z, coord in molecule.atoms])
        (xmin, ymin, zmin) = np.min(coords, axis=0) - self.padding
        (xmax, ymax, zmax) = np.max(coords, axis=0) + self.padding
        
        grid_points = np.mgrid[
            xmin:xmax:self.spacing, 
            ymin:ymax:self.spacing, 
            zmin:zmax:self.spacing,
        ].transpose(1, 2, 3, 0)
        self.ampls = np.array([basis(grid_points) for basis in bases]).reshape(len(bases), -1)
        self.weight = self.spacing ** 3

    def build_fock(self, P: np.ndarray, H_core: np.ndarray, ERI: np.ndarray) -> tuple[np.ndarray, float]:
        J = np.einsum('pqrs,rs->pq', ERI, P, optimize=True)
        density = (P @ self.ampls * self.ampls).sum(0)
        v_x = self.Cx * np.clip(density, 1e-12, None) ** (1.0 / 3.0)
        E_xc = (self.weight * density * 0.75 * v_x).sum()
        V_xc = self.ampls @ (self.weight * v_x * self.ampls).T
        
        F = H_core + J + V_xc
        E_elec = (P * (H_core + 0.5 * J)).sum() + E_xc 
        
        return F, E_elec
    
class SphericalKohnShamDFT(QuantumMethod):
    def __init__(self, num_radial=50, num_angular=100):
        self.num_radial = num_radial
        self.num_angular = num_angular
        self.ampls = None
        self.weight = None
        self.Cx = -(3.0 / np.pi) ** (1.0 / 3.0)

    def _generate_grid(self, center: np.ndarray, atom_radius=1.0):
        x, dx = np.linspace(-0.99, 0.99, self.num_radial, retstep=True) 
        r = atom_radius * (1 + x) / (1 - x)
        r_w = (atom_radius * 2 / (1 - x) ** 2) * dx
        
        indices = np.arange(0, self.num_angular, dtype=float) + 0.5
        phi = np.arccos(1 - 2 * indices / self.num_angular)
        theta = np.pi * (1 + 5 ** 0.5) * indices
        ang_coords = np.vstack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]).T
        ang_w = np.ones(self.num_angular) * (4 * np.pi / self.num_angular)

        coords, weights = [], []
        for i in range(self.num_radial):
            shell_coords = ang_coords * r[i] + center
            shell_weights = ang_w * r_w[i] * (r[i] ** 2) # spherical jacobian
            coords.append(shell_coords)
            weights.append(shell_weights)
            
        return np.vstack(coords), np.concatenate(weights)

    def _becke_weights(self, all_coords, atoms):
        num_atoms = len(atoms)
        num_points = len(all_coords)
        atom_centers = np.array([a[1] for a in atoms])
        
        dist_matrix = np.zeros((num_atoms, num_points))
        for i in range(num_atoms):
            dist_matrix[i] = np.linalg.norm(all_coords - atom_centers[i], axis=1)

        R_AB = np.zeros((num_atoms, num_atoms))
        for i in range(num_atoms):
            for j in range(num_atoms):
                R_AB[i, j] = np.linalg.norm(atom_centers[i] - atom_centers[j])

        def p(x): return 1.5 * x - 0.5 * x ** 3
        becke_weights = np.ones((num_atoms, num_points))

        for A in range(num_atoms):
            for B in range(num_atoms):
                if A == B: continue
                mu = (dist_matrix[A] - dist_matrix[B]) / R_AB[A, B]
                f = p(p(p(mu))) 
                becke_weights[A] *= 0.5 * (1.0 - f)

        return becke_weights / np.sum(becke_weights, axis=0)

    def setup(self, molecule: Molecule, bases: list[ContractedGaussian]):
        all_coords, raw_weights, atom_indices = [], [], []

        for i, (_, center) in enumerate(molecule.atoms):
            coords, weights = self._generate_grid(center)
            all_coords.append(coords)
            raw_weights.append(weights)
            atom_indices.append(np.full(len(weights), i))

        all_coords = np.vstack(all_coords)
        raw_weights = np.concatenate(raw_weights)
        atom_indices = np.concatenate(atom_indices)

        becke_matrix = self._becke_weights(all_coords, molecule.atoms)
        final_weights = np.zeros_like(raw_weights)
        for i in range(len(raw_weights)):
            final_weights[i] = raw_weights[i] * becke_matrix[atom_indices[i], i]

        self.ampls = np.array([bf(all_coords) for bf in bases]).reshape(len(bases), -1)
        self.weight = final_weights

    def build_fock(self, P: np.ndarray, H_core: np.ndarray, ERI: np.ndarray) -> tuple[np.ndarray, float]:
        J = np.einsum('pqrs,rs->pq', ERI, P, optimize=True)
        density = (P @ self.ampls * self.ampls).sum(0)
        v_x = self.Cx * np.clip(density, 1e-12, None) ** (1.0 / 3.0)
        E_xc = (self.weight * density * 0.75 * v_x).sum()
        V_xc = self.ampls @ (self.weight * v_x * self.ampls).T
        
        F = H_core + J + V_xc
        E_elec = (P * (H_core + 0.5 * J)).sum() + E_xc 
        return F, E_elec