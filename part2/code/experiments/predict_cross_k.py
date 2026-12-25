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

Fallback (fixed 14 Dec 2026, before any data): a fit group with no measured
spatial-frequency series (for instance if the Gleeson table column turns out
to be a fit output and is excluded) but with measured series at two or more
spatial frequencies is tested ACROSS SERIES instead. It calibrates on the
series whose K is nearest 8.97 rad/um and predicts every series at another K
without refitting. For Zanutta 2016 that is: calibrate on 1400 lines/mm
(K = 8.80), predict 600 and 1000 lines/mm. In that mode the calibration has
no growth curve, so k_bleach is held at its config value.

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
sys.path.insert(0, os.path.join(HERE, ".."))

import numpy as np
import yaml

import fit_multidataset as fm
import paths

TRAIN_K, K_TOL = 8.97, 0.1
OUT = paths.result_json("results_cross_k_prediction.json")


published_hold = fm.published_hold


def draw_param_sets(res: dict, max_n: int | None = None) -> list[dict]:
    base = {**res["fixed"], **res["params"]}
    free = res["free"]
    logd = np.asarray(res["bootstrap"]["log_draws"])
    if max_n:
        logd = logd[:max_n]
    return [{**base, **dict(zip(free, np.exp(row)))} for row in logd]


def predict(test: list[fm.Series], res: dict, chunk: int = 100, train_K: float = TRAIN_K) -> dict:
    sets = draw_param_sets(res)
    point = fm.simulate(test, [res["params"] | res["fixed"]])[0]
    draws = []
    for i in range(0, len(sets), chunk):
        draws += fm.simulate(test, sets[i:i + chunk])
    out = []
    for js, s in enumerate(test):
        D = np.array([d[js] for d in draws])                    # (n_draws, n_points)
        lo, med, hi = np.quantile(D, [0.025, 0.5, 0.975], axis=0)
        sf = s.meta["x_quantity"] == "spatial_frequency"
        Ks = [2 * math.pi * x / 1000.0 for x in s.x] if sf else [s.K] * len(s.x)
        pts = []
        for i, (K, y) in enumerate(zip(Ks, s.y)):
            pts.append(dict(x=float(s.x[i]), x_quantity=s.meta["x_quantity"], K=K, y=float(y),
                            pred=float(point[js][i]), pred_median=float(med[i]),
                            band95=[float(lo[i]), float(hi[i])],
                            rel_error=float((point[js][i] - y) / y),
                            inside_band=bool(lo[i] <= y <= hi[i]),
                            in_training_K=abs(K - train_K) <= K_TOL))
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


def choose_train_test(grp: list[fm.Series]):
    """(mode, train_K, train, test, free) for one fit group; see the module
    docstring for the rule, which was fixed before any data existed."""
    train = [s for s in grp if s.K is not None and abs(s.K - TRAIN_K) <= K_TOL
             and s.meta["x_quantity"] in ("exposure_time", "dose")]
    test = [s for s in grp if s.meta["x_quantity"] == "spatial_frequency"]
    if train and test:
        return "growth_to_spatial_frequency", TRAIN_K, train, test, ["kappa", "dn_max", "k_bleach"]
    Ks = sorted({round(s.K, 2) for s in grp if s.K is not None})
    if len(Ks) >= 2:
        train_K = min(Ks, key=lambda k: abs(k - TRAIN_K))
        train = [s for s in grp if s.K is not None and round(s.K, 2) == train_K]
        test = [s for s in grp if s.K is not None and round(s.K, 2) != train_K]
        free = ["kappa", "dn_max"]
        if any(s.meta["x_quantity"] in ("exposure_time", "dose") for s in train):
            free.append("k_bleach")
        return "across_series_fallback", train_K, train, test, free
    return "none", TRAIN_K, train, test, ["kappa", "dn_max", "k_bleach"]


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
    for mc in sorted({s.group for s in meas}):
        grp = [s for s in meas if s.group == mc]
        cfg = grp[0].medium_config
        mode, train_K, train, test, free = choose_train_test(grp)
        if not train or not test:
            msg = (f"{mc}: needs measured growth curves at K={TRAIN_K} and a spatial-frequency "
                   f"series, or measured series at two or more K (have train {len(train)}, "
                   f"test {len(test)})")
            print(f"[predict_cross_k] {msg}")
            result["missing"].append(msg)
            continue
        holds = {"prior": {k: fm.load_medium_defaults(cfg)[k] for k in ("D0", "sigma")}}
        pub = published_hold(cfg)
        if pub:
            holds["published"] = pub
        result["media"][mc] = {"mode": mode, "train_K": train_K,
                               "train_series": [s.name for s in train],
                               "test_series": [s.name for s in test]}
        for hold_name, hold in holds.items():
            print(f"[predict_cross_k] {mc} ({mode}, train K={train_K}), D0/sigma held at "
                  f"{hold_name}: {hold}")
            res = fm.fit_medium(train, cfg, free, args.n_boot, args.n_starts, args.workers,
                                fixed=hold)
            pred = predict(test, res, train_K=train_K)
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
    print(f"wrote {paths.display(args.out)}")
    return result


if __name__ == "__main__":
    main()
