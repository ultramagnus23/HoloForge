"""
WP3: reciprocity test on constant-dose, variable-intensity data.

Zanutta et al. 2016, Fig. 4: Dn against writing intensity at a constant total
dose (42 mJ/cm^2), at 600, 1000 and 1400 lines/mm. The twin's manuscript runs
use gamma = 1. Two fits are reported with equal prominence:

  gamma_1      gamma held at 1 (the manuscript's assumption)
  gamma_free   gamma fitted

with the same other free parameters (default: what the data identifies), and
for each the per-series NRMSE. "The error the gamma = 1 assumption costs" is
the NRMSE difference per series. gamma's bootstrap interval says whether 1 is
excluded.

Note on what gamma = 1 predicts here. With time and intensity entering
separately (see fit_multidataset.py), gamma = 1 makes the reaction
dose-reciprocal but not the diffusion, which runs on wall-clock time: at
constant dose a lower intensity gives the monomer longer to diffuse. So the
gamma = 1 model has its own intensity trend, reported as `model_loglog_slope`
next to the data's slope. The statement "gamma = 1 predicts a flat line" in
DIGITIZE_TODO.md holds for the pre-v3 dose-as-time mapping, not for this one.

This script does not change any downstream number. If gamma moves, the media
configs and every simulation that uses them change in WP4.

Usage: python experiments/fit_reciprocity.py [--n-boot 500]
Writes results_reciprocity.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import numpy as np

import fit_multidataset as fm
import paths

OUT = paths.result_json("results_reciprocity.json")


def loglog_slope(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = (x > 0) & (y > 0)
    return float(np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)[0]) if ok.sum() >= 2 else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--n-starts", type=int, default=6)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    series, _ = fm.load_series()
    recip = [s for s in series if s.is_measurement and s.meta["x_quantity"] == "intensity"]
    if not recip:
        print("[fit_reciprocity] no measured constant-dose intensity series "
              "(Zanutta 2016 Fig. 4). WP0 data missing; nothing written.")
        return None
    result = dict(script="experiments/fit_reciprocity.py", git_commit=fm._git_commit(),
                  n_boot=args.n_boot, media={})
    for mc in sorted({s.group for s in recip}):
        ss = [s for s in recip if s.group == mc]
        cfg = ss[0].medium_config
        base_free = [f for f in fm.default_free(ss) if f != "gamma"]
        variants = {}
        for name, free, fixed in (("gamma_1", base_free, {"gamma": 1.0}),
                                  ("gamma_free", base_free + ["gamma"], None)):
            print(f"[fit_reciprocity] {mc}: {name}, free = {free}")
            res = fm.fit_medium(ss, cfg, free, args.n_boot, args.n_starts, args.workers,
                                fixed=fixed)
            for s_out, s in zip(res["series"], ss):
                s_out["data_loglog_slope"] = loglog_slope(s.x, s.y)
                s_out["model_loglog_slope"] = loglog_slope(s.x, s_out["y_model"])
            variants[name] = res
        g1, gf = variants["gamma_1"], variants["gamma_free"]
        cost = [dict(name=a["name"], nrmse_gamma_1=a["nrmse"], nrmse_gamma_free=b["nrmse"],
                     nrmse_cost_of_gamma_1=a["nrmse"] - b["nrmse"],
                     data_loglog_slope=a["data_loglog_slope"],
                     model_loglog_slope_gamma_1=a["model_loglog_slope"],
                     model_loglog_slope_gamma_free=b["model_loglog_slope"])
                for a, b in zip(g1["series"], gf["series"])]
        gs = gf["bootstrap_summary"]["gamma"]
        summary = dict(gamma_fit=gf["params"]["gamma"], gamma_ci95=gs["ci95"],
                       gamma_1_inside_ci95=bool(gs["ci95"][0] <= 1.0 <= gs["ci95"][1]),
                       per_series=cost)
        for c in cost:
            print(f"  {c['name']}: NRMSE gamma=1 {c['nrmse_gamma_1']:.3f}, "
                  f"gamma free {c['nrmse_gamma_free']:.3f}; slope data "
                  f"{c['data_loglog_slope']:.3f}, model(gamma=1) {c['model_loglog_slope_gamma_1']:.3f}")
        print(f"  gamma = {summary['gamma_fit']:.3f}, 95% CI {gs['ci95']}")
        result["media"][mc] = dict(summary=summary, variants=variants)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {paths.display(args.out)}")
    return result


if __name__ == "__main__":
    main()
