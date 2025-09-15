import os

import QMCUtils
from pyscf import gto, mcscf, scf, tools
from pyscf.shciscf import shci

dice_binary = "/projects/bcdd/amahajan1/new_dice/bin/Dice"

mol = gto.M(atom="geom.xyz", verbose=4, basis="6-31+g(d)", max_memory=10000, symmetry=1)
norb_frozen = 4

mf = scf.RHF(mol)
mf.chkfile = "mf.chk"
mf.level_shift = 0.4
mf.kernel()
mo1 = mf.stability()[0]
mf = mf.newton().run(mo1, mf.mo_occ)
mo1 = mf.stability()[0]
mf = mf.newton().run(mo1, mf.mo_occ)
mf.stability()
mf.analyze()
tools.molden.from_mo(mol, "mf.molden", mf.mo_coeff)

norb_act = 4
nelec_act = 4
mc0 = mcscf.CASSCF(mf, norb_act, nelec_act)
mc0.fcisolver.wfnsym = "Bu"
mc0.fcisolver.spin = 0
mc0.fix_spin_(ss=0)
n = 2
mo = mc0.sort_mo_by_irrep(
    {"Ag": 0, "Bu": 0, "Au": n, "Bg": n},
    {"Ag": 3 * n + 1, "Bu": 3 * n, "Au": 0, "Bg": 0},
)
mc0.frozen = norb_frozen
mc0.mc1step(mo)

norb_act = 40
nelec_act = mol.nelectron - 2 * norb_frozen
mc = shci.SHCISCF(mf, norb_act, nelec_act)
mc.mo_coeff = mc0.mo_coeff
mc.frozen = norb_frozen
mc.max_cycle_macro = 10
mc.fcisolver.sweep_iter = [0]
mc.fcisolver.sweep_epsilon = [1e-4]
mc.fcisolver.nPTiter = 0
mc.fcisolver.scratchDirectory = "/scratch/bcdd/amahajan1/tmp/bd"
mc.fcisolver.mpiprefix = "mpirun -np 10"
mc.fcisolver.extraline = ["writebestdeterminants 1000000"]
mc.fcisolver.initialStates = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23]
]
mc.fcisolver.treversal = 1
mc.fcisolver.DoRDM = False
shci.dryrun(mc, mc.mo_coeff)
os.system(
    f"mv input.dat dice.dat; {mc.fcisolver.mpiprefix} {dice_binary} dice.dat > dice.out; rm -f shci.e"
)

QMCUtils.run_afqmc(
    mc,
    dt=0.005,
    ndets=[10000, 100000],
    nwalk_per_proc=5,
    nblocks=1000,
    burn_in=100,
    norb_frozen=norb_frozen,
    nproc=30,
    cholesky_threshold=0.0,
)
