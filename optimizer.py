import numpy as np
from tqdm import tqdm
from molecule import Molecule
from basis_set import BasisSet
from engine import SCF
from methods import QuantumMethod

class SCFOptimizer:
    def __init__(self, molecule: Molecule, basis_set: BasisSet, method: QuantumMethod, step_size: float = 1e-3):
        self.molecule = molecule
        self.basis_set = basis_set
        self.method = method
        self.step_size = step_size 

    def _make_molecule(self, coords: np.ndarray) -> Molecule:
        return Molecule(
            atoms=[(z, coords[i]) for i, (z, _) in enumerate(self.molecule.atoms)], 
            charge=self.molecule.charge, 
            multiplicity=self.molecule.multiplicity
        )

    def _compute_energy(self, coords: np.ndarray, verbosity: int = 0) -> float:
        molecule = self._make_molecule(coords)
        scf = SCF(molecule=molecule, basis_set=self.basis_set, method=self.method)
        wf = scf.run(verbose=(verbosity >= 3), conv_tol=1e-5)
        return 1000. if wf is None else wf.energy # large penalty if not converged

    def _compute_gradient(self, coords: np.ndarray, energy: float, verbosity: int = 0) -> np.ndarray:
        grad = np.zeros_like(coords)
        
        with tqdm(total=coords.size, disable=verbosity < 1, leave=False) as pbar:
            for i in range(coords.shape[0]):
                for j in range(coords.shape[1]):
                    forward_coords = coords.copy()
                    forward_coords[i, j] += self.step_size
                    forward_energy = self._compute_energy(forward_coords, verbosity)
                    grad[i, j] = (forward_energy - energy) / self.step_size
                    pbar.update(1)
                
        return grad

    def optimize(self, max_steps=50, grad_tol=1e-4, initial_alpha=0.5, verbosity=0):
        if verbosity >= 1: 
            print()
            print("==========================================")
            print("  Starting Steepest Descent Optimization")
            print("==========================================")

        coords = np.stack([coords for _, coords in self.molecule.atoms])
        energy = self._compute_energy(coords, verbosity)
        
        for step in range(max_steps):
            grad = self._compute_gradient(coords, energy, verbosity)
            max_force = np.max(np.abs(grad))
            
            if verbosity >= 1: print(f"Step {step:3d} | Energy: {energy:.8f} | Max Force: {max_force:.6f}")
        
            if max_force < grad_tol:
                if verbosity >= 1: print("\n*** Geometry Converged! ***")
                break
                
            alpha = initial_alpha
            accepted = False
            while not accepted:
                new_coords = coords - alpha * grad
                new_energy = self._compute_energy(new_coords, verbosity)
                
                if new_energy < energy:
                    coords = new_coords
                    energy = new_energy
                    break
                
                alpha *= 0.5
                if verbosity >= 2: print(f"    [!] Energy increased. Shrinking step size to {alpha:.4f}")
                
                if alpha < 1e-5:
                    if verbosity >= 1: 
                        print("\n*** Optimization stalled. Forcing exit. ***")
                        print("==========================================")
                    return self._make_molecule(coords)
        
        if verbosity >= 1: print("==========================================")
        return self._make_molecule(coords)