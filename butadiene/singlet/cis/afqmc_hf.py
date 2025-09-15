from ad_afqmc import config

config.afqmc_config["use_gpu"] = True
import json

from ad_afqmc import run_afqmc

options = {
    "dt": 0.005,
    "n_eql": 3,
    "n_ene_blocks": 1,
    "n_sr_blocks": 5,
    "n_blocks": 1000,
    "n_walkers": 400,
    "n_batch": 1,
    "walker_type": "rhf",
    "trial": "rhf",
    "memory_mode": "high",
    "vhs_mixed_precision": True,
    "trial_mixed_precision": True,
}
e_afqmc, err_afqmc = run_afqmc.run_afqmc(options=options)
if err_afqmc is None:
    err_afqmc = 0.001
data = {"afqmc": e_afqmc, "stoc_err": err_afqmc}
with open("data.rhf.json", "w") as f:
    json.dump(data, f, indent=4)
