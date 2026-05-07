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

class KohnShamDFT(QuantumMethod):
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