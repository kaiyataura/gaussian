import numpy as np
from molecule import Molecule

class Wavefunction:
    def __init__(self, molecule: Molecule, method: str, E_tot: float, S: np.ndarray, P: np.ndarray, C: np.ndarray, eps: np.ndarray):
        self.molecule = molecule
        self.method = method
        self.energy = E_tot
        self.S = S
        self.P = P
        self.C = C
        self.eps = eps

    @property
    def homo_lumo_gap(self) -> float:
        homo_idx = (self.molecule.num_electrons // 2) - 1
        lumo_idx = homo_idx + 1
        return self.eps[lumo_idx] - self.eps[homo_idx]
