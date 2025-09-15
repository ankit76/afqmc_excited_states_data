import json

import numpy as np
from ad_afqmc import config
from pyscf import cc, gto, scf, tools

config.setup_jax()
import pickle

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
eS, cS = mycc.eomee_ccsd_singlet(nroots=n_states)
print(f"EOM-CCSD Singlet: {mycc.e_tot + eS}")
h_to_ev = 27.211386245988
states = {}
ci1 = np.array(mycc.t1)
ci2 = mycc.t2 + np.einsum("ia,jb->ijab", ci1, ci1)
ci2 = ci2.transpose(0, 2, 1, 3)
for n in range(n_states):
    r1, r2 = mycc.vector_to_amplitudes(cS[n])
    r1 = np.array(r1)
    r2 = np.array(r2)
    r2 = r2.transpose(0, 2, 1, 3)
    wave_data = {"r1": r1, "r2": r2, "ci1": ci1, "ci2": ci2}
    norb = mol.nao - norb_frozen
    rdm1 = np.zeros((norb, norb))
    nelec = (mol.nelec[0] - norb_frozen, mol.nelec[1] - norb_frozen)
    nocc = nelec[0]
    i, a = np.unravel_index(np.argmax(np.abs(r1)), r1.shape)
    a = a + nocc
    print(f"{n} state: i: {i}, a: {a}, r1_max: {np.max(np.abs(r1))}")
    states[n] = {}
    states[n]["exc"] = (int(i) + norb_frozen, int(a) + norb_frozen)
    states[n]["energy"] = float(eS[n]) * h_to_ev
    rdm1[: nelec[0], : nelec[0]] = np.eye(nelec[0])
    rdm1[i, i] = 0.5
    rdm1[a, a] = 0.5
    rdm1[i, a] = 0.5
    rdm1[a, i] = 0.5
    wave_data["rdm1"] = np.array([rdm1, rdm1])
    trial = wavefunctions.cisd_eom(norb, nelec)
    with open(f"trial.{n}.pkl", "wb") as f:
        pickle.dump([trial, wave_data], f)
    with open(f"wave_data.{n}.pkl", "wb") as f:
        pickle.dump([norb, nelec, wave_data], f)

data = {
    "excited_states": states,
    "hf": mf.e_tot,
    "ccsd": mycc.e_tot,
    "ccsdpt": mycc.e_tot + et,
}
with open("data.json", "w") as f:
    json.dump(data, f, indent=4)
