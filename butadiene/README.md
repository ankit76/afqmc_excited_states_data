# Butadiene AFQMC calculations

Input and output files for PySCF and ad_afqmc calculations for singlet and triplet states of butadiene can be found in the corresponding directories.

Energies in Hartree:

```python
ndets_gs = np.array([1, 10, 100, 1000, 10000])
energies_gs = np.array(
    [-1.55499535e02, -1.55494977e02, -1.55495218e02, -1.55495656e02, -1.55495202e02]
)
energies_gs_stoc_err = np.array([0.0017, 0.0015, 0.0014, 0.001, 0.0009])
energy_gs_cisd = -1.55493882e02
energy_gs_cisd_stoc_err = 0.0003
ndets_singlet = np.array([2, 10, 100, 1000, 10000, 100000])
energies_singlet = np.array(
    [
        -1.552334914e02,
        -1.55233547e02,
        -1.55246671e02,
        -1.55252820e02,
        -1.55256098e02,
        -1.552578339e02,
    ]
)
energies_singlet_stoc_err = np.array([0.002, 0.0017, 0.001, 0.001, 0.0009, 0.0014])
energy_singlet_eom_cisd = -1.55256370e02
energy_singlet_eom_cisd_stoc_err = 0.0003
energy_singlet_cis = -1.55243439e02
energy_singlet_cis_stoc_err = 0.0004
ndets_triplet = np.array([1, 10, 100, 1000, 10000])
energies_triplet = np.array(
    [-1.55365602e02, -1.55370075e02, -1.55370156e02, -1.55369122e02, -1.55368534e02]
)
energies_triplet_stoc_err = np.array([0.0022, 0.0014, 0.0014, 0.001, 0.0007])
energy_triplet_cisd = -1.55368725e02
energy_triplet_cisd_stoc_err = 0.0003
```
