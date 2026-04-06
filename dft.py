import numpy as np
from scipy.linalg import eigh, fractional_matrix_power
from basis_set import BasisSet
from integrator import Integrator
from gaussian import ContractedGaussian
import time
from typing import Literal
from tqdm import tqdm

ELEMENT_NUMBERS = {
    'H': 1, 'HE': 2, 'LI': 3, 'BE': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'NE': 10, 
    'NA': 11, 'MG': 12, 'AL': 13, 'SI': 14, 'P': 15, 'S': 16, 'CL': 17, 'AR': 18, 'K': 19, 'CA': 20
}

class SCF:
    def __init__(self, 
                 atoms: list[tuple[str, tuple[float, float, float]]], 
                 basis_set: BasisSet, 
                 charge: int = 0,
                 method: Literal['HF', 'DFT'] = 'HF',
                 grid_padding: float = 4.0, # only for DFT mode
                 grid_spacing: float = 0.05 # only for DFT mode
                 ):
        if method not in ['HF', 'DFT']:
            raise ValueError("`method` must be 'HF' or 'DFT'")
        self.method = method
            
        self.basis: list[ContractedGaussian] = []
        self.atoms: list[tuple[int, np.ndarray]] = []
        num_protons = 0
        for elem, center in atoms:
            Z = ELEMENT_NUMBERS[elem.upper()]
            self.basis.extend(basis_set[elem, center])
            self.atoms.append((Z, np.array(center)))
            num_protons += Z
        self.num_electrons = (num_protons - charge) // 2
        self.padding = grid_padding
        self.spacing = grid_spacing
        
    def run(self, verbose=False, max_iters=200) -> float | None:
        if verbose: print("Calculating Nuclear Repulsion Energy...")
        E_nuc = 0.0
        for i in range(len(self.atoms)):
            for j in range(i + 1, len(self.atoms)):
                Z_A, A = self.atoms[i]
                Z_B, B = self.atoms[j]
                E_nuc += (Z_A * Z_B) / np.linalg.norm(A - B)
                
        integrator = Integrator(self.atoms)

        if verbose: print("Generating Overlap and Core Energy Matrices...")
        N = len(self.basis)
        total_1e = N * (N + 1) // 2
        S, T, V = np.zeros((N, N)), np.zeros((N, N)), np.zeros((N, N))
        with tqdm(total=total_1e, disable=not verbose, leave=False) as pbar:
            for i in range(N):
                for j in range(i, N):
                    S[i, j] = S[j, i] = integrator.overlap(self.basis[i], self.basis[j])
                    T[i, j] = T[j, i] = integrator.kinetic(self.basis[i], self.basis[j])
                    V[i, j] = V[j, i] = integrator.potential(self.basis[i], self.basis[j])
                    pbar.update(1)
        H_core = T + V

        if verbose: print("Generating Electron Repulsion Integral Tensor...")
        M = N * (N + 1) // 2
        total_eri = M * (M + 1) // 2
        ERI = np.zeros((N, N, N, N))
        Q2 = np.zeros((N, N)) # Squared Schwarz bounds

        with tqdm(total=total_eri, disable=not verbose, leave=False) as pbar:
            for i in range(N):
                for j in range(i + 1):
                    val = integrator.ERI(self.basis[i], self.basis[j], self.basis[i], self.basis[j])
                    Q2[i, j] = Q2[j, i] = val
                    ERI[i, j, i, j] = val
                    ERI[j, i, i, j] = val
                    ERI[i, j, j, i] = val
                    ERI[j, i, j, i] = val
                    pbar.update(1)

            for i in range(N):
                for j in range(i + 1):
                    for k in range(i + 1):
                        for l in range(j if k == i else k + 1): # skip ERI[i, j, i, j]
                            if Q2[i, j] * Q2[k, l] < 1e-18: pbar.update(1); continue
                            val = integrator.ERI(self.basis[i], self.basis[j], self.basis[k], self.basis[l])
                            ERI[i, j, k, l] = val
                            ERI[j, i, k, l] = val
                            ERI[i, j, l, k] = val
                            ERI[j, i, l, k] = val
                            ERI[k, l, i, j] = val
                            ERI[l, k, i, j] = val
                            ERI[k, l, j, i] = val
                            ERI[l, k, j, i] = val
                            pbar.update(1)

        ampls: None | np.ndarray = None # for typing
        weight: None | float = None # for typing
        Cx: None | np.ndarray = None # for typing
        if self.method == 'DFT':
            if verbose: print("Generating Grid for DFT...")
            coords = np.array([atom[1] for atom in self.atoms])
            (xmin, ymin, zmin) = np.min(coords, axis=0) - self.padding
            (xmax, ymax, zmax) = np.max(coords, axis=0) + self.padding
            grid_points = np.mgrid[
                xmin:xmax:self.spacing, 
                ymin:ymax:self.spacing, 
                zmin:zmax:self.spacing,
            ].transpose(1, 2, 3, 0)
            ampls = np.array([bf(grid_points) for bf in self.basis]).reshape(len(self.basis), -1)
            weight = self.spacing ** 3
            Cx = -(3.0 / np.pi) ** (1.0 / 3.0)

        if verbose: print("\n--- Running SCF Loop with DIIS ---")

        X = fractional_matrix_power(S, -0.5)
        P = np.zeros_like(S)
        E_prev = 0.0
        F_list, error_list = [], []

        for i in range(max_iters):
            J = np.einsum('pqrs,rs->pq', ERI, P, optimize=True) # Coulomb matrix

            if self.method == 'DFT': # LDA functional
                assert ampls is not None and weight is not None and Cx is not None # for typing
                density = (P @ ampls * ampls).sum(0) # density grid
                v_x = Cx * np.clip(density, 1e-12, None) ** (1.0 / 3.0)
                E_xc = (weight * density * 0.75 * v_x).sum()
                V_xc = ampls @ (weight * v_x * ampls).T

                F = H_core + J + V_xc # Fock matrix
                E_elec = (P * (H_core + 0.5 * J)).sum() + E_xc
            else: 
                K = 0.5 * np.einsum('prqs,rs->pq', ERI, P, optimize=True) # Exchange matrix
                F = H_core + J - K # Fock matrix
                E_elec = 0.5 * (P * (H_core + F)).sum()
            
            E_total = E_elec + E_nuc
            
            dE = abs(E_total - E_prev)
            if verbose: print(f"Iter {i:2d} | Energy: {E_total: .8f} | dE: {dE:.2e}")
            
            if i > 0 and dE < 1e-6:
                if verbose: print("\n*** SCF Converged ***\n")
                return E_total
                
            E_prev = E_total
            
            if i > 0:
                SPF = S @ P @ F
                error_matrix = SPF.T - SPF

                F_list.append(F)
                error_list.append(error_matrix)
                if len(F_list) > 6: 
                    F_list.pop(0)
                    error_list.pop(0)

            diis_size = len(F_list)
            if diis_size >= 2: # DIIS
                errors = np.asarray(error_list).reshape(diis_size, -1)
                B_core = errors @ errors.T 
                
                B = np.zeros((diis_size + 1, diis_size + 1))
                B[:diis_size, :diis_size] = B_core
                B[-1, :-1] = -1
                B[:-1, -1] = -1
                
                target = np.zeros(diis_size + 1)
                target[-1] = -1
                
                try: c = np.linalg.solve(B, target)
                except np.linalg.LinAlgError:
                    c = np.zeros(diis_size + 1)
                    c[-2] = 1.0 

                F = np.tensordot(c[:-1], np.asarray(F_list), axes=1)

            F_prime = X.T @ F @ X
            eps, C_prime = eigh(F_prime)
            C = X @ C_prime
            
            C_occ = C[:, :self.num_electrons]
            P = 2.0 * (C_occ @ C_occ.T)

        if verbose: print("\n*** SCF Failed to Converge ***\n")
        return None

if __name__ == "__main__":
    scf = SCF(
        atoms = [
            ('O', (0.,0.,0.)),
            ('H', (1.7952397,0.,0.)),
            ('H', (-0.44949212,1.73805708,0.)),
        ],
        basis_set=BasisSet.from_gbs("gbs/6-31g.gbs"), 
        charge=0,
        method='HF'
    )
    # scf = SCF(
    #     atoms = [
    #         ('O', (2.866,  -0.25,   0.)),
    #         ('C', (3.7321, 0.25,    0.)),
    #         ('C', (2.,     0.25,    0.)),
    #         ('H', (4.0421, -0.2869, 0.)),
    #         ('H', (4.269,  0.56,    0.)),
    #         ('H', (3.4221, 0.7869,  0.)),
    #         ('H', (2.31,   0.7869,  0.)),
    #         ('H', (1.4631, 0.56,    0.)),
    #         ('H', (1.6,    -0.286,  0.)),
    #     ],
    #     basis_set=BasisSet.from_gbs("gbs/6-31g.gbs"), 
    #     charge=0,
    #     method='HF'
    # )
    # scf = SCF(
    #     atoms=[
    #         ('O', (0.0, 0.0, 0.0)),
    #         ('C', (0.0, 0.0, 2.195861612)),
    #         ('O', (0.0, 0.0, 2 * 2.195861612)) 
    #     ],
    #     basis_set=BasisSet.from_gbs("gbs/6-31g.gbs"), 
    #     charge=0
    # )
    res = scf.run(verbose=True)
    if res is None: print("Failed to converge")
    else: print(f"Energy: {res} Hartrees")