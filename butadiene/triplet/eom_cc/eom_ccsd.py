import numpy as np
from ad_afqmc import config
from pyscf import cc, gto, scf, tools

config.setup_jax()

from ad_afqmc import pyscf_interface, wavefunctions

mol = gto.M(atom="geom.xyz", verbose=4, basis="6-31+g(d)", max_memory=10000)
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

mycc.verbose = 5
n_states = 5
eS, cS = mycc.eomee_ccsd_triplet(nroots=n_states)
print(f"EOM-CCSD Triplet: {mycc.e_tot + eS}")
h_to_ev = 27.211386245988
print(f"Excitation energies in eV: {h_to_ev * eS}")
states = {}
ci1 = np.array(mycc.t1)
ci2 = mycc.t2 + np.einsum("ia,jb->ijab", ci1, ci1)
ci2 = ci2.transpose(0, 2, 1, 3)
for n in range(n_states):
    r1, (r2aa, r2ab) = cc.eom_rccsd.vector_to_amplitudes_triplet(
        cS[n], mycc.nmo, mycc.nocc
    )
    r1 = np.array(r1)
    r2aa = np.array(r2aa)
    r2ab = np.array(r2ab)
    print(
        f"r1: {np.linalg.norm(r1)**2}, r2aa: {np.linalg.norm(r2aa)**2}, r2ab: {np.linalg.norm(r2ab)**2}"
    )
    norb = mol.nao - norb_frozen
    rdm1 = np.zeros((norb, norb))
    nelec = (mol.nelec[0] - norb_frozen, mol.nelec[1] - norb_frozen)
    nocc = nelec[0]
    i, a = np.unravel_index(np.argmax(np.abs(r1)), r1.shape)
    a = a + nocc
    print(f"{n} state: i: {i}, a: {a}, r1_max: {np.max(np.abs(r1))}")
    states[n] = {}
