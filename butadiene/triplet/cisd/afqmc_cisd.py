from ad_afqmc import config
config.afqmc_config["use_gpu"] = True
from ad_afqmc import run_afqmc
import json

options = {
    "dt": 0.005,
    "n_eql": 3,
    "n_ene_blocks": 1,
    "n_sr_blocks": 5,
    "n_blocks": 800,
    "n_walkers": 500,
    "n_batch": 1,
    "walker_type": "rhf",
    "trial": "uhf",
    "vhs_mixed_precision": False,
    "trial_mixed_precision": False
}
e_afqmc, err_afqmc = run_afqmc.run_afqmc(options=options)
if err_afqmc is None:
    err_afqmc = 0.001
data = {"afqmc": e_afqmc, "stoc_err": err_afqmc}
with open("data.rhf.json", "w") as f:
    json.dump(data, f, indent=4)

