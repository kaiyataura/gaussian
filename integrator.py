import numpy as np
from scipy.special import hyp1f1
from gaussian import PrimitiveGaussian, ContractedGaussian

class Integrator:
    def __init__(self, atoms):
        self.atoms = atoms
        self._cache_S = {}
        self._cache_V = {}
        self._cache_ERI = {}

    @staticmethod
    def _dist2(A, B): return np.sum((A - B) ** 2)

    @staticmethod
    def _Fm(m, x):
        if x < 1e-8: return 1.0 / (2.0 * m + 1.0)
        return (1.0 / (2.0 * m + 1.0)) * hyp1f1(m + 0.5, m + 1.5, -x)
    
    @staticmethod
    def _add_angular(prim: PrimitiveGaussian, axis: int, value: int):
        n = list(prim.angular)
        n[axis] += value
        return PrimitiveGaussian(prim.exp, prim.center, (n[0],n[1],n[2]))

    def overlap_prim(self, a: PrimitiveGaussian, b: PrimitiveGaussian):
        res = self._cache_S.get((a,b))
        if res is not None: return res

        p = a.exp + b.exp
        if sum(a.angular) == 0 and sum(b.angular) == 0:
            mu = (a.exp * b.exp) / p
            res = (np.pi / p) ** 1.5 * np.exp(-mu * self._dist2(a.center, b.center))
        elif sum(a.angular) > 0:
            P = (a.exp * a.center + b.exp * b.center) / p
            ax = next(i for i, v in enumerate(a.angular) if v > 0)
            a_m1 = self._add_angular(a, ax, -1)
            res = (P[ax] - a.center[ax]) * self.overlap_prim(a_m1, b)
            if a.angular[ax] > 1: res += a_m1.angular[ax] / (2.0 * p) * self.overlap_prim(self._add_angular(a, ax, -2), b)
            if b.angular[ax] > 0: res += b.angular[ax] / (2.0 * p) * self.overlap_prim(a_m1, self._add_angular(b, ax, -1))
        else: return self.overlap_prim(b, a)
        self._cache_S[a,b] = res
        self._cache_S[b,a] = res
        return res

    def kinetic_prim(self, a: PrimitiveGaussian, b: PrimitiveGaussian):
        kinetic = 0.0
        for ax in range(3):
            b_p2 = self._add_angular(b, ax, 2)
            kinetic += -2.0 * b.exp ** 2 * self.overlap_prim(a, b_p2) \
                + b.exp * (2.0 * b.angular[ax] + 1) * self.overlap_prim(a, b)
            if b.angular[ax] >= 2:
                b_m2 = self._add_angular(b, ax, -2)
                kinetic += -0.5 * b.angular[ax] * (b.angular[ax] - 1) * self.overlap_prim(a, b_m2)
        return kinetic

    def _potential_prim(self, a: PrimitiveGaussian, b: PrimitiveGaussian, Z_C, C, m: int = 0):
        res = self._cache_V.get((a,b,tuple(C),m))
        if res is not None: return res

        p = a.exp + b.exp
        P = (a.exp * a.center + b.exp * b.center) / p

        if sum(a.angular) == 0 and sum(b.angular) == 0:
            mu = (a.exp * b.exp) / p
            pre = -Z_C * (2.0 * np.pi / p) * np.exp(-mu * self._dist2(a.center, b.center))
            res = pre * self._Fm(m, p * self._dist2(P, C))
        elif sum(a.angular) > 0:
            ax = next(i for i, v in enumerate(a.angular) if v > 0)
            a_m1 = self._add_angular(a, ax, -1)
            res = (P[ax] - a.center[ax]) * self._potential_prim(a_m1, b, Z_C, C, m) - (P[ax] - C[ax]) * self._potential_prim(a_m1, b, Z_C, C, m + 1)
            if a.angular[ax] > 1:
                a_m2 = self._add_angular(a, ax, -2)
                res += a_m1.angular[ax] / (2.0 * p) * (self._potential_prim(a_m2, b, Z_C, C, m) - self._potential_prim(a_m2, b, Z_C, C, m + 1))
            if b.angular[ax] > 0:
                b_m1 = self._add_angular(b, ax, -1)
                res += b.angular[ax] / (2.0 * p) * (self._potential_prim(a_m1, b_m1, Z_C, C, m) - self._potential_prim(a_m1, b_m1, Z_C, C, m + 1))
        else: return self._potential_prim(b, a, Z_C, C, m)
        self._cache_V[a,b,tuple(C),m] = res 
        self._cache_V[b,a,tuple(C),m] = res 
        return res
    
    def potential_prim(self, a: PrimitiveGaussian, b: PrimitiveGaussian):
        v = 0.0
        for Z, C in self.atoms:
            v += self._potential_prim(a, b, Z, C)
        return v

    def ERI_prim(self, a: PrimitiveGaussian, b: PrimitiveGaussian, c: PrimitiveGaussian, d: PrimitiveGaussian, m:int = 0):
        res = self._cache_ERI.get((a,b,c,d,m))
        if res is not None: return res

        p = a.exp + b.exp
        q = c.exp + d.exp
        P = (a.exp * a.center + b.exp * b.center) / p
        Q = (c.exp * c.center + d.exp * d.center) / q
        alpha_w = (p * q) / (p + q)
        W = (p * P + q * Q) / (p + q)

        if sum(a.angular) + sum(b.angular) + sum(c.angular) + sum(d.angular) == 0:
            mu_ab = (a.exp * b.exp) / p; mu_cd = (c.exp * d.exp) / q
            pre = (2.0 * np.pi ** 2.5) / (p * q * np.sqrt(p + q))
            exp_t = np.exp(-mu_ab * self._dist2(a.center, b.center) - mu_cd * self._dist2(c.center, d.center))
            res = pre * exp_t * self._Fm(m, alpha_w * self._dist2(P, Q))
        elif sum(a.angular) > 0:
            ax = next(i for i, v in enumerate(a.angular) if v > 0)
            a_m1 = self._add_angular(a, ax, -1)
            
            term = (P[ax] - a.center[ax]) * self.ERI_prim(a_m1, b, c, d, m) + (W[ax] - P[ax]) * self.ERI_prim(a_m1, b, c, d, m + 1)
            if a.angular[ax] > 1:
                a_m2 = self._add_angular(a, ax, -2)
                term += a_m1.angular[ax] / (2.0 * p) * (self.ERI_prim(a_m2, b, c, d, m) - (alpha_w / p) * self.ERI_prim(a_m2, b, c, d, m + 1))
            if b.angular[ax] > 0:
                b_m1 = self._add_angular(b, ax, -1)
                term += b.angular[ax] / (2.0 * p) * (self.ERI_prim(a_m1, b_m1, c, d, m) - (alpha_w / p) * self.ERI_prim(a_m1, b_m1, c, d, m + 1))
            if c.angular[ax] > 0:
                c_m1 = self._add_angular(c, ax, -1)
                term += c.angular[ax] / (2.0 * (p + q)) * self.ERI_prim(a_m1, b, c_m1, d, m + 1)
            if d.angular[ax] > 0:
                d_m1 = self._add_angular(d, ax, -1)
                term += d.angular[ax] / (2.0 * (p + q)) * self.ERI_prim(a_m1, b, c, d_m1, m + 1)
            res = term
        elif sum(b.angular) > 0: return self.ERI_prim(b, a, c, d, m)
        elif sum(c.angular) > 0: return self.ERI_prim(c, d, a, b, m)
        else: return self.ERI_prim(d, c, a, b, m)

        self._cache_ERI[a,b,c,d,m] = res
        self._cache_ERI[b,a,c,d,m] = res
        self._cache_ERI[a,b,d,c,m] = res
        self._cache_ERI[b,a,d,c,m] = res
        self._cache_ERI[c,d,a,b,m] = res
        self._cache_ERI[c,d,b,a,m] = res
        self._cache_ERI[d,c,a,b,m] = res
        self._cache_ERI[d,c,b,a,m] = res
        return res

    def overlap(self, a: ContractedGaussian, b: ContractedGaussian):
        s = 0.0
        for pa, ca in zip(a.prims, a.coeffs):
            for pb, cb in zip(b.prims, b.coeffs):
                weight = ca * cb * pa.norm * pb.norm
                s += weight * self.overlap_prim(pa, pb)
        return s
    
    def kinetic(self, a: ContractedGaussian, b: ContractedGaussian):
        t = 0.0
        for pa, ca in zip(a.prims, a.coeffs):
            for pb, cb in zip(b.prims, b.coeffs):
                weight = ca * cb * pa.norm * pb.norm
                t += weight * self.kinetic_prim(pa, pb)
        return t
    
    def potential(self, a: ContractedGaussian, b: ContractedGaussian):
        v = 0.0
        for pa, ca in zip(a.prims, a.coeffs):
            for pb, cb in zip(b.prims, b.coeffs):
                weight = ca * cb * pa.norm * pb.norm
                v += weight * self.potential_prim(pa, pb)
        return v

    def ERI(self, a: ContractedGaussian, b: ContractedGaussian, c: ContractedGaussian, d: ContractedGaussian):
        eri = 0.0
        for pa, ca in zip(a.prims, a.coeffs):
            for pb, cb in zip(b.prims, b.coeffs):
                mu_ab = (pa.exp * pb.exp) / (pa.exp + pb.exp)
                if mu_ab * self._dist2(pa.center, pb.center) > 23: continue # exp_new < 1e-10
                    
                for pc, cc in zip(c.prims, c.coeffs):
                    for pd, cd in zip(d.prims, d.coeffs):
                        mu_cd = (pc.exp * pd.exp) / (pc.exp + pd.exp)
                        if mu_cd * self._dist2(pc.center, pd.center) > 23: continue # exp_new < 1e-10
                            
                        weight = ca * cb * cc * cd * pa.norm * pb.norm * pc.norm * pd.norm
                        eri += weight * self.ERI_prim(pa, pb, pc, pd)
        return eri