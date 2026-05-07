from engine import *
from methods import *

if __name__ == "__main__":
    scf = SCF(
        Molecule([
            ('O', (0.,          0.,         0.)),
            ('H', (1.7952397,   0.,         0.)),
            ('H', (-0.44949212, 1.73805708, 0.)),
        ], charge=0, multiplicity=1),
        basis_set=BasisSet.from_gbs("gbs/6-31g.gbs"), 
        # method=HartreeFock()
        method=KohnShamDFT()
    )

    # scf = SCF(
    #     Molecule([
    #         ('O', (2.866,  -0.25,   0.)),
    #         ('C', (3.7321, 0.25,    0.)),
    #         ('C', (2.,     0.25,    0.)),
    #         ('H', (4.0421, -0.2869, 0.)),
    #         ('H', (4.269,  0.56,    0.)),
    #         ('H', (3.4221, 0.7869,  0.)),
    #         ('H', (2.31,   0.7869,  0.)),
    #         ('H', (1.4631, 0.56,    0.)),
    #         ('H', (1.6,    -0.286,  0.)),
    #     ], charge=0, multiplicity=1),
    #     basis_set=BasisSet.from_gbs("gbs/6-31g.gbs"), 
    #     method=HartreeFock()
    # )
    
    # scf = SCF(
    #     Molecule([
    #         ('O', (0.0, 0.0, 0.0)),
    #         ('C', (0.0, 0.0, 2.195861612)),
    #         ('O', (0.0, 0.0, 2 * 2.195861612)) 
    #     ], charge=0, multiplicity=1),
    #     basis_set=BasisSet.from_gbs("gbs/6-31g.gbs"), 
    #     method=HartreeFock()
    # )

    wf = scf.run(verbose=True)
    if wf is None: print("Failed to converge")
    else: print(f"Energy: {wf.energy} Hartrees")