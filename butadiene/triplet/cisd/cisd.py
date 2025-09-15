import numpy as np
from pyscf import gto, scf, cc, tools
import json
from ad_afqmc import pyscf_interface
import pickle

mol = gto.M(atom="geom.xyz", verbose=4, basis="6-31+g(d)", max_memory=10000, spin=2)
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

mycc = cc.CCSD(mf)
mycc.frozen = norb_frozen
mycc.kernel()
et = mycc.ccsd_t()
print(f"CCSD(T) energy: {mycc.e_tot + et}")

pyscf_interface.prep_afqmc(mycc)


