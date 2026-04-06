from gaussian import ContractedGaussian

ANGULAR_MAP = {
    'S': [(0,0,0)],
    'P': [(1,0,0), (0,1,0), (0,0,1)],
    'D': [(2,0,0), (0,2,0), (0,0,2), (1,1,0), (1,0,1), (0,1,1)],
}

class BasisSet:
    def __init__(self, basis_dict: dict[str, list[tuple[tuple[int, int, int], list]]]):
        self.basis_dict = basis_dict

    @staticmethod
    def from_gbs(file):
        basis_dict: dict[str, list[tuple[tuple, list]]] = {}
        with open(file, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip() and not line.startswith('!')]
            
        i = 0
        while i < len(lines):
            line = lines[i]
            if line == '****':
                i += 1
                continue
                
            parts = line.split()
            if len(parts) == 2 and parts[1] == '0':
                elem_symbol = parts[0].upper()
                basis_dict[elem_symbol] = []
                i += 1
                
                while i < len(lines) and lines[i] != '****':
                    shell_header = lines[i].split()
                    shell_type = shell_header[0].upper()
                    num_primitives = int(shell_header[1])
                    i += 1
                    
                    prims = []
                    for _ in range(num_primitives):
                        prims.append([float(x.replace('D', 'E')) for x in lines[i].split()])
                        i += 1
                    
                    if shell_type in ANGULAR_MAP:
                        for angular in ANGULAR_MAP[shell_type]:
                            basis_dict[elem_symbol].append((angular, [(p[0], p[1]) for p in prims]))
                            
                    elif shell_type == 'SP':
                        for angular in ANGULAR_MAP['S']:
                            basis_dict[elem_symbol].append((angular, [(p[0], p[1]) for p in prims]))
                        for angular in ANGULAR_MAP['P']:
                            basis_dict[elem_symbol].append((angular, [(p[0], p[2]) for p in prims]))
            else:
                i += 1
        return BasisSet(basis_dict)

    def __getitem__(self, key: str | tuple[str, tuple[float, float, float]]) -> list[ContractedGaussian]:
        """
        - `bs[elem_symbol]` returns the basis functions for `elem_symbol` centered at (0.0, 0.0, 0.0)
        - `bs[elem_symbol, center]` returns the basis functions for `elem_symbol` centered at `center`
        """
        if isinstance(key, tuple) and len(key) == 2:
            elem_symbol, center = key
        elif isinstance(key, str):
            elem_symbol = key
            center = (0.0, 0.0, 0.0)
        else:
            raise TypeError("Key must be an atom symbol string or a tuple of (elem_symbol, center).")
            
        shells = self.basis_dict.get(elem_symbol.upper())
        if shells is None:
            raise KeyError(f"Basis set for element {elem_symbol} is not defined.")
            
        return [
            ContractedGaussian(
                center=center, 
                angular=angular, 
                exps=[exp for exp, _ in prims],
                coeffs=[coeff for _, coeff in prims]
            ) for angular, prims in shells
        ]