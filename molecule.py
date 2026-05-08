import numpy as np
from typing import Union, Iterable, overload

atom = tuple[int, np.ndarray]
atom_input = tuple[int | str, tuple[float,float,float] | Iterable[float] | np.ndarray]

ELEMENT_NUMBERS = {
    'H': 1, 'HE': 2, 'LI': 3, 'BE': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'NE': 10, 
    'NA': 11, 'MG': 12, 'AL': 13, 'SI': 14, 'P': 15, 'S': 16, 'CL': 17, 'AR': 18, 'K': 19, 'CA': 20,
    'SC': 21, 'TI': 22, 'V': 23, 'CR': 24, 'MN': 25, 'FE': 26, 'CO': 27, 'NI': 28, 'CU': 29, 'ZN': 30,
    'GA': 31, 'GE': 32, 'AS': 33, 'SE': 34, 'BR': 35, 'KR': 36, 'RB': 37, 'SR': 38, 'Y': 39,
    'ZR': 40, 'NB': 41, 'MO': 42, 'TC': 43, 'RU': 44, 'RH': 45, 'PD': 46, 'AG': 47, 'CD': 48,
    'IN': 49, 'SN': 50, 'SB': 51, 'TE': 52, 'I': 53, 'XE': 54
}
class Molecule:
    @overload
    def __init__(self, atoms: list[atom_input], charge: int = 0, multiplicity: int = 1): ...

    @overload
    def __init__(self, atoms: list[atom], charge: int = 0, multiplicity: int = 1): ...

    @overload
    def __init__(self, atoms: str, charge: int = 0, multiplicity: int = 1): ...

    def __init__(self, atoms: list[atom_input] | list[atom] | str, charge: int = 0, multiplicity: int = 1):
        self.charge = charge
        self.multiplicity = multiplicity
        if isinstance(atoms, str): self.atoms = self._parse_xyz(atoms)
        elif isinstance(atoms, Iterable):
            self.atoms = [(ELEMENT_NUMBERS[z] if isinstance(z, str) else z, np.array(c)) for z,c in atoms]
        else: raise ValueError("Invalid atom list input.")
        
        self.num_protons = sum(Z for Z, _ in self.atoms)
        self.num_electrons = self.num_protons - self.charge
        
        if self.num_electrons % 2 != 0 or self.multiplicity != 1:
            raise NotImplementedError("Open-shell systems are not supported yet.")

    @staticmethod
    def _parse_xyz(xyz: str) -> list[atom]:
        atoms = []
        lines = [line.strip() for line in xyz.strip().split('\n') if line.strip()]
        for line in lines:
            parts = line.split()
            if len(parts) != 4: continue
            symbol = parts[0].upper()
            coords = np.array([float(x) for x in parts[1:4]])
            if symbol not in ELEMENT_NUMBERS:
                raise ValueError(f"Element {symbol} not supported.")
            atoms.append((ELEMENT_NUMBERS[symbol], coords))
        return atoms