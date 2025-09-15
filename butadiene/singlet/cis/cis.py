import numpy as np
from ad_afqmc import config
from pyscf import gto, scf, tdscf, tools

config.setup_jax()
import pickle

from ad_afqmc import pyscf_interface, wavefunctions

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

pyscf_interface.prep_afqmc(mf, norb_frozen=norb_frozen)

n_states = 5
mytd = tdscf.TDA(mf)
mytd.verbose = 5
mytd.max_cycle = 500
mytd.nstates = n_states
eCIS, cCIS = mytd.kernel()
print(f"TDHF excitation energies: {eCIS}")
states = {}
for n in range(n_states):
    ci1 = cCIS[n][0][norb_frozen:, :]
    ci1 = np.array(ci1)
    wave_data = {"ci1": ci1}
    norb = mol.nao - norb_frozen
    rdm1 = np.zeros((norb, norb))
    nelec = (mol.nelec[0] - norb_frozen, mol.nelec[1] - norb_frozen)
    nocc = nelec[0]
    i, a = np.unravel_index(np.argmax(np.abs(ci1)), ci1.shape)
    a = a + nocc
    print(f"{n} state: i: {i}, a: {a}, ci1_max: {np.max(np.abs(ci1))}")
    rdm1[: nelec[0], : nelec[0]] = np.eye(nelec[0])
    rdm1[i, i] = 0.5
    rdm1[a, a] = 0.5
    rdm1[i, a] = 0.5
    rdm1[a, i] = 0.5
    wave_data["rdm1"] = np.array([rdm1, rdm1])
    trial = wavefunctions.cis(norb, nelec)
    with open(f"trial.{n}.pkl", "wb") as f:
        pickle.dump([trial, wave_data], f)
    with open(f"wave_data.{n}.pkl", "wb") as f:
        pickle.dump([norb, nelec, wave_data], f)
