from engine import *
from methods import *
from optimizer import *

if __name__ == "__main__":
    H2O = Molecule([
            ('O', (0.,          0.,         0.)),
            ('H', (1.7952397,   0.,         0.)),
            ('H', (-0.44949212, 1.73805708, 0.)),
    ], charge=0, multiplicity=1)

    EtOH = Molecule([
        ('O', (2.866,  -0.25,   0.)),
        ('C', (3.7321, 0.25,    0.)),
        ('C', (2.,     0.25,    0.)),
        ('H', (4.0421, -0.2869, 0.)),
        ('H', (4.269,  0.56,    0.)),
        ('H', (3.4221, 0.7869,  0.)),
        ('H', (2.31,   0.7869,  0.)),
        ('H', (1.4631, 0.56,    0.)),
        ('H', (1.6,    -0.286,  0.)),
    ], charge=0, multiplicity=1)
    
    CO2 = Molecule([
        ('O', (0.0, 0.0, -2.195861612)),
        ('C', (0.0, 0.0, 0.0)),
        ('O', (0.0, 0.0, 2.195861612)) 
    ], charge=0, multiplicity=1),

    # wf = SCF(
    #     molecule=H2O,
    #     basis_set=BasisSet.from_gbs("gbs/6-31g.gbs"),
    #     method=SphericalKohnShamDFT()
    # ).run(verbose=True)
    # if wf is None: print("Failed to converge")
    # else: print(f"Energy: {wf.energy} Hartrees")

    H2O_opt = Molecule([
            ('O', (0., 0., 0.)),
            ('H', (4., 0., 0.)),
            ('H', (0., 4., 0.)),
    ], charge=0, multiplicity=1)

    print(H2O_opt.atoms)
    mol = SCFOptimizer(
        molecule=H2O_opt,
        basis_set=BasisSet.from_gbs("gbs/6-31g.gbs"),
        method=SphericalKohnShamDFT(),
    ).optimize(grad_tol=0.01, verbosity=2)
    print(mol.atoms)