"""WP4 plumbing: the P1 tier and its summary, on a synthetic WP1 fit."""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(CODE, "experiments"))
sys.path.insert(0, os.path.join(CODE, "analysis"))

import manifest as mf  # noqa: E402
import posterior_gain as pg  # noqa: E402


def _fake_fit(tmp_path, n_boot=30):
    rng = np.random.default_rng(1)
    free = ["kappa", "dn_max", "k_bleach"]
    centre = np.log([0.05, 4e-3, 0.02])
    logd = (centre + 0.1 * rng.standard_normal((n_boot, 3))).tolist()
    res = dict(free=free, params=dict(kappa=0.05, dn_max=4e-3, k_bleach=0.02),
               fixed=dict(gamma=1.0, D0=0.025, sigma=0.0092, alpha_D=1.0),
               bootstrap=dict(log_draws=logd))
    p = tmp_path / "fit.json"
    p.write_text(json.dumps(dict(media=dict(groupA=res))))
    return str(p)


def test_p1_empty_without_wp1(tmp_path):
    assert mf.build_P1_jobs(fit_path=str(tmp_path / "missing.json")) == []


def test_p1_jobs_and_matched_kappa(tmp_path):
    path = _fake_fit(tmp_path)
    jobs = mf.build_P1_jobs(fit_path=path, n_draws=4)
    # 4 draws x 3 cells x 2 methods x 1 seed
    assert len(jobs) == 4 * len(mf.P1_CELLS_PERIOD_PX) * 2
    assert len({j["config_hash"] for j in jobs}) == 4 * len(mf.P1_CELLS_PERIOD_PX)
    c = jobs[0]["config"]
    assert c["posterior_group"] == "groupA"
    # dose chosen so that the best-fit kappa maps to the nominal twin kappa
    assert math.isclose(c["operating_dose_mJ_cm2"], (2.0 / 0.05) * 10.0)
    assert {j["experiment_id"] for j in jobs} == {"P1"}


def test_summary_pairs_and_flags_reduced(tmp_path):
    entries = {}
    for d, g in enumerate([0.5, -0.2, 1.0, 0.3]):
        cfg = dict(K_nominal=3.27, operating_dose_mJ_cm2=400.0)
        entries[("groupA", 48, 2.0, d)] = dict(config=cfg, psnr=dict(MIL=[10 + g], BSGD=[10.0]))
    entries[("groupA", 48, 2.0, 9)] = dict(config=dict(K_nominal=3.27), psnr=dict(MIL=[11.0]))
    out = pg.summarize(entries)
    p = out["pooled"]
    assert p["n"] == 4 and math.isclose(p["frac_draws_mil_wins"], 0.75)
    assert math.isclose(p["median_gain_dB"], 0.4, abs_tol=1e-9)
    assert out["reduced_draw"] is True
    assert len(out["incomplete"]) == 1
    assert out["n_draws_per_group"] == {"groupA": 4}
