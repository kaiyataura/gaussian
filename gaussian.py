import numpy as np
import math

class PrimitiveGaussian:
    def __init__(self, exp: float, center: np.ndarray, angular: tuple[int, int, int]):
        self.exp = exp
        self.center = center
        self.angular = angular
        self.norm = self._compute_norm()
        self._hash = hash((self.exp, self.angular, tuple(self.center)))

    def _compute_norm(self) -> float:
        base = (2.0 * self.exp / np.pi) ** 0.75
        if sum(self.angular) == 0: return base
        l, m, n = self.angular
        num = (8.0 * self.exp) ** (l + m + n) * math.factorial(l) * math.factorial(m) * math.factorial(n)
        den = math.factorial(2 * l) * math.factorial(2 * m) * math.factorial(2 * n)
        return base * np.sqrt(num / den)
    
    def __call__(self, coords: np.ndarray):
        diff = coords - self.center
        return self.norm \
            * np.prod(diff ** self.angular, axis=-1) \
            * np.exp(-self.exp * np.sum(diff ** 2, axis=-1))
    
    def __eq__(self, other):
        return isinstance(other, PrimitiveGaussian) \
            and self.exp == other.exp \
            and self.angular == other.angular \
            and (self.center == other.center).all()

    def __hash__(self):
        return self._hash

class ContractedGaussian:
    def __init__(
            self, 
            center: tuple[float, float, float] | np.ndarray, 
            angular: tuple[int, int, int], 
            exps: list[float],
            coeffs: list[float]
            ):
        self.center = np.array(center, dtype=float)
        self.angular = angular
        assert len(exps) == len(coeffs)
        self.prims = [PrimitiveGaussian(exp, self.center, self.angular) for exp in exps]
        self.exps = np.array(exps)
        self.coeffs = np.array(coeffs)
        self.norms = np.array([pg.norm for pg in self.prims])
    
    def __call__(self, coords: np.ndarray):
        if not self.prims: return np.zeros(coords.shape[:-1])
        return sum(coeff * prim(coords) for coeff, prim in zip(self.coeffs, self.prims))

    def __len__(self):
        return len(self.prims)