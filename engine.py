import numpy as np
from scipy.linalg import eigh, fractional_matrix_power
from tqdm import tqdm

from molecule import Molecule
from basis_set import BasisSet
from integrator import Integrator
from wavefunction import Wavefunction
from methods import QuantumMethod

class SCF:
    def __init__(self, molecule: Molecule, basis_set: BasisSet, method: QuantumMethod):
        self.molecule = molecule
        self.basis_set = basis_set
        self.bases = [basis for atom in self.molecule.atoms for basis in self.basis_set[atom]]
        self.method = method

    def _generate_matrices(self, verbose: bool):
        integrator = Integrator(self.molecule.atoms)
        N = len(self.bases)
        
        if verbose: print("Generating Overlap and Core Energy Matrices...")
        S = np.zeros((N, N))
        T = np.zeros((N, N))
        V = np.zeros((N, N))
        
        total_1e = N * (N + 1) // 2
        with tqdm(total=total_1e, disable=not verbose, leave=False) as pbar:
            for i in range(N):
                for j in range(i, N):
                    S[i, j] = S[j, i] = integrator.overlap(self.bases[i], self.bases[j])
                    T[i, j] = T[j, i] = integrator.kinetic(self.bases[i], self.bases[j])
                    V[i, j] = V[j, i] = integrator.potential(self.bases[i], self.bases[j])
                    pbar.update(1)
                    
        H_core = T + V

        if verbose: print("Generating Electron Repulsion Integral Tensor...")
        M = N * (N + 1) // 2
        total_eri = M * (M + 1) // 2
        ERI = np.zeros((N, N, N, N))
        Q2 = np.zeros((N, N))

        with tqdm(total=total_eri, disable=not verbose, leave=False) as pbar:
            for i in range(N):
                for j in range(i + 1):
                    val = integrator.ERI(self.bases[i], self.bases[j], self.bases[i], self.bases[j])
                    Q2[i, j] = Q2[j, i] = val
                    ERI[i, j, i, j] = ERI[j, i, i, j] = ERI[i, j, j, i] = ERI[j, i, j, i] = val
                    pbar.update(1)

            for i in range(N):
                for j in range(i + 1):
                    for k in range(i + 1):
                        for l in range(j if k == i else k + 1):
                            if Q2[i, j] * Q2[k, l] < 1e-18: 
                                pbar.update(1)
                                continue
                            val = integrator.ERI(self.bases[i], self.bases[j], self.bases[k], self.bases[l])
                            ERI[i, j, k, l] = ERI[j, i, k, l] = ERI[i, j, l, k] = ERI[j, i, l, k] = val
                            ERI[k, l, i, j] = ERI[l, k, i, j] = ERI[k, l, j, i] = ERI[l, k, j, i] = val
                            pbar.update(1)
                            
        return S, H_core, ERI

    def run(self, max_iters=200, conv_tol=1e-6, verbose=True) -> Wavefunction | None:
        E_nuc = 0.0
        for i in range(len(self.molecule.atoms)):
            for j in range(i + 1, len(self.molecule.atoms)):
                Z_A, A = self.molecule.atoms[i]
                Z_B, B = self.molecule.atoms[j]
                E_nuc += (Z_A * Z_B) / np.linalg.norm(A - B)
        
        self.method.setup(self.molecule, self.bases)

        S, H_core, ERI = self._generate_matrices(verbose)
        X = fractional_matrix_power(S, -0.5)
        P = np.zeros_like(S)
        E_prev = 0.0
        F_list, error_list = [], []

        if verbose: print(f"\n--- Starting {self.method.__class__.__name__} SCF ---")

        for i in range(max_iters):
            F, E_elec = self.method.build_fock(P, H_core, ERI)
            
            E_total = E_elec + E_nuc
            dE = abs(E_total - E_prev)
            
            if verbose: print(f"Iter {i:2d} | Energy: {E_total: .8f} | dE: {dE:.2e}")
            
            if i > 0 and dE < conv_tol:
                if verbose: print("\n*** SCF Converged ***\n")
                F_prime = X.T @ F @ X
                eps, C_prime = eigh(F_prime)
                C = X @ C_prime
                return Wavefunction(self.molecule, self.method.__class__.__name__, float(E_total), S, P, C, eps)
                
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
            if diis_size >= 2:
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
            
            C_occ = C[:, :self.molecule.num_electrons // 2]
            P = 2.0 * (C_occ @ C_occ.T)

        if verbose: print("\n*** SCF Failed to Converge ***\n")
        return None