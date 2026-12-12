"""
WP2: held-out prediction across spatial frequency.

Per medium: calibrate on the measured growth curves at K = 8.97 rad/um only
(Gleeson et al. 2011 Fig. 3 / Fig. 4; any series whose K is within 0.1 rad/um
of 8.97), then predict the saturated n1 at every spatial frequency of the
measured `x_quantity: spatial_frequency` series (Gleeson Fig. 5 / Tables 6, 8)
without refitting. Every bootstrap draw of the calibration is pushed through
the prediction, so each K gets a prediction band, not just a point.

At one spatial frequency D0 and sigma are not identifiable (they trade off
against kappa through H(K) at that K alone), so they must be held. Two holds
are reported side by side, because the cross-K prediction depends on them:
  prior      the values in configs/media/<medium>.yaml
  published  the values transcribed into data/literature/published_parameters.yaml
             (Gleeson Tables 6 and 8, Bruder 2017), if present
Neither is tuned on the test data. A point of the test series at the training
K is flagged `in_training_K` and excluded from the held-out error.

A failure at some K is a result: the JSON records where and by how much, and
nothing here drops it.

Usage: python experiments/predict_cross_k.py [--n-boot 500]
Writes results_cross_k_prediction.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import yaml

import fit_multidataset as fm

TRAIN_K, K_TOL = 8.97, 0.1
OUT = os.path.join(fm.CODE, "results_cross_k_prediction.json")


def published_hold(medium_config: str) -> dict | None:
    """Geometric mean of the transcribed D0 and sigma values, in model units."""
    rows = fm.compare_published(medium_config, {}, {})
    vals = {}
    for r in rows:
        vals.setdefault(r["parameter"], []).append(r["published"])
    if "D0" not in vals or "sigma" not in vals:
        return None
    return {k: float(np.exp(np.mean(np.log(v)))) for k, v in vals.items()}


def draw_param_sets(res: dict, max_n: int | None = None) -> list[dict]:
    base = {**res["fixed"], **res["params"]}
    free = res["free"]
    logd = np.asarray(res["bootstrap"]["log_draws"])
    if max_n:
        logd = logd[:max_n]
    return [{**base, **dict(zip(free, np.exp(row)))} for row in logd]


def predict(test: list[fm.Series], res: dict, chunk: int = 100) -> dict:
    sets = draw_param_sets(res)
    point = fm.simulate(test, [res["params"] | res["fixed"]])[0]
    draws = []
    for i in range(0, len(sets), chunk):
        draws += fm.simulate(test, sets[i:i + chunk])
    out = []
    for js, s in enumerate(test):
        D = np.array([d[js] for d in draws])                    # (n_draws, n_points)
        lo, med, hi = np.quantile(D, [0.025, 0.5, 0.975], axis=0)
        Ks = [2 * math.pi * x / 1000.0 for x in s.x]
        pts = []
        for i, (K, y) in enumerate(zip(Ks, s.y)):
            pts.append(dict(sf_lines_per_mm=float(s.x[i]), K=K, y=float(y),
                            pred=float(point[js][i]), pred_median=float(med[i]),
                            band95=[float(lo[i]), float(hi[i])],
                            rel_error=float((point[js][i] - y) / y),
                            inside_band=bool(lo[i] <= y <= hi[i]),
                            in_training_K=abs(K - TRAIN_K) <= K_TOL))
        held = [p for p in pts if not p["in_training_K"]]
        out.append(dict(name=s.name, figure=s.meta["figure"], geometry=s.meta["geometry"],
                        points=pts,
                        heldout_nrmse=fm.nrmse([p["pred"] for p in held], [p["y"] for p in held])
                        if len(held) > 1 else None,
                        heldout_median_abs_rel_error=float(np.median([abs(p["rel_error"]) for p in held]))
                        if held else None,
                        heldout_frac_inside_band=float(np.mean([p["inside_band"] for p in held]))
                        if held else None))
    return dict(series=out, n_draws=len(sets))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--n-starts", type=int, default=6)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    series, excluded = fm.load_series()
    meas = [s for s in series if s.is_measurement]
    result = dict(script="experiments/predict_cross_k.py", git_commit=fm._git_commit(),
                  train_K=TRAIN_K, n_boot=args.n_boot, media={}, missing=[])
    for mc in sorted({s.medium_config for s in meas}):
        train = [s for s in meas if s.medium_config == mc and s.K is not None
                 and abs(s.K - TRAIN_K) <= K_TOL
                 and s.meta["x_quantity"] in ("exposure_time", "dose")]
        test = [s for s in meas if s.medium_config == mc
                and s.meta["x_quantity"] == "spatial_frequency"]
        if not train or not test:
            msg = (f"{mc}: needs measured growth curves at K={TRAIN_K} "
                   f"(have {len(train)}) and a measured spatial-frequency series (have {len(test)})")
            print(f"[predict_cross_k] {msg}")
            result["missing"].append(msg)
            continue
        holds = {"prior": {k: fm.load_medium_defaults(mc)[k] for k in ("D0", "sigma")}}
        pub = published_hold(mc)
        if pub:
            holds["published"] = pub
        result["media"][mc] = {}
        for hold_name, hold in holds.items():
            print(f"[predict_cross_k] {mc}, D0/sigma held at {hold_name}: {hold}")
            res = fm.fit_medium(train, mc, ["kappa", "dn_max", "k_bleach"], args.n_boot,
                                args.n_starts, args.workers, fixed=hold)
            pred = predict(test, res)
            for s in pred["series"]:
                print(f"  {s['name']}: held-out NRMSE {s['heldout_nrmse']}, "
                      f"median |rel err| {s['heldout_median_abs_rel_error']}, "
                      f"inside 95% band {s['heldout_frac_inside_band']}")
            result["media"][mc][hold_name] = dict(
                hold=hold, calibration=dict(params=res["params"], series=[
                    dict(name=s["name"], nrmse=s["nrmse"]) for s in res["series"]],
                    bootstrap_summary=res["bootstrap_summary"]),
                prediction=pred)
    if not result["media"]:
        print("[predict_cross_k] nothing to predict; WP0 data missing. Nothing written.")
        return result
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {os.path.relpath(args.out, fm.CODE)}")
    return result


if __name__ == "__main__":
    main()
