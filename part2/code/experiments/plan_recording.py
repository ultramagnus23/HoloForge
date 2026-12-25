"""
WP5, Step 4 of docs/recording_protocol.md: write down the predictions and the
two designs BEFORE the test exposures.

Input
  --fit   a results JSON from experiments/fit_multidataset.py, run on the
          Step 1 calibration exposures of the recording film only (so the
          posterior is this film's, from this session)
  --plan  a plan YAML (template: data/recording/plan_example.yaml): film,
          geometry, intensity, the K2 doses, the targets, the design grid

Output  results_recording_plan.json (refuses to overwrite it once committed)
  cross_k      dn1 predicted at K2 for every planned dose: point value and a
               95% band over the calibration posterior
  designs      for each K in the plan and each target:
                 mil     the (dose, visibility) the calibrated model chooses,
                         by minimizing the posterior-median relative miss
                         over the plan's grid (a robust design, not a
                         best-fit one)
                 linear  the media-blind design: visibility 1 and the dose
                         a linear dose response gives, with the slope
                         fitted through the origin to the lowest-dose points
                         of the K1 calibration series. The same slope is
                         used at every K, because a linear-transfer design
                         has no spatial-frequency dependence: it is the
                         laboratory version of the paper's BSGD baseline.
               each with the model's predicted dn1 (point, 95% band) and
               predicted relative miss, so the comparison is on record
               before any measurement
  reciprocity  the predicted dn1 ratio between the two calibration
               intensities at equal dose, if the plan lists them
  checks       targets beyond the first efficiency maximum (where dn1 is not
               single-valued in the measured efficiency) are refused, and a
               "low" target where the two designs already disagree by more
               than the plan's tolerance is flagged, because then it is no
               control

Usage
  python experiments/plan_recording.py --fit results_recording_calibration.json \
      --plan data/recording/plan.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import numpy as np
import yaml

import fit_multidataset as fm
import paths
import grating_kinetics as gk

OUT = paths.result_json("results_recording_plan.json")
MAX_ROWS = 20000


# --------------------------------------------------------------------------
# Model evaluation
# --------------------------------------------------------------------------

def posterior_sets(medium_result: dict, max_draws: int | None) -> tuple[dict, list[dict]]:
    """Best-fit parameter set and the bootstrap draws, as full parameter dicts."""
    base = {**medium_result["fixed"], **medium_result["params"]}
    free = medium_result["free"]
    logd = np.asarray(medium_result["bootstrap"]["log_draws"], float)
    if max_draws:
        logd = logd[:max_draws]
    return base, [{**base, **dict(zip(free, np.exp(row)))} for row in logd]


def dn1_at(param_sets: list[dict], points: list[tuple[float, float, float]], intensity: float,
           cure: bool, dark_time: float) -> np.ndarray:
    """dn1 for every (parameter set, point); a point is (K, dose, V).

    Intensity is the total mean intensity (mW/cm^2), so the exposure time of a
    point is dose / intensity. Returns an array of shape (n_sets, n_points).
    """
    out = np.zeros((len(param_sets), len(points)))
    per = max(1, MAX_ROWS // max(len(points), 1))
    for i0 in range(0, len(param_sets), per):
        chunk = param_sets[i0:i0 + per]
        cols = {k: [] for k in ("K", "a", "t_end", "V", *fm.PARAMS, "alpha_D")}
        for p in chunk:
            for K, dose, V in points:
                cols["K"].append(K); cols["a"].append(intensity)
                cols["t_end"].append(dose / intensity); cols["V"].append(V)
                for k in (*fm.PARAMS, "alpha_D"):
                    cols[k].append(p[k])
        n = len(cols["K"])
        rows = gk.Rows(**{k: np.asarray(v, float) for k, v in cols.items()},
                       cure=np.full(n, cure), dark_time=np.full(n, dark_time))
        _, dn1 = gk.integrate(rows)
        out[i0:i0 + len(chunk)] = dn1[:, -1].reshape(len(chunk), len(points))
    return out


def band(values: np.ndarray) -> list[float]:
    lo, hi = np.quantile(values, [0.025, 0.975])
    return [float(lo), float(hi)]


# --------------------------------------------------------------------------
# Plan pieces
# --------------------------------------------------------------------------

def linear_slope(series: fm.Series, n_points: int) -> dict:
    """Least-squares slope of dn1 against dose through the origin, on the
    n lowest-dose points: the calibration a linear-transfer design makes."""
    order = np.argsort(series.x)[:n_points]
    x, y = series.x[order], series.y[order]
    slope = float(np.dot(x, y) / np.dot(x, x))
    return dict(slope_dn1_per_mJ_cm2=slope, points_used=[[float(a), float(b)] for a, b in zip(x, y)])


def lookup_dose(series: fm.Series, target: float) -> dict:
    """The empirical design: read the dose for `target` straight off the
    measured K1 calibration curve (monotone envelope, linear interpolation),
    with no model at all. At K1 it should match MIL (it is the data); at K2 it
    ignores the spatial-frequency dependence, which is what the model adds."""
    order = np.argsort(series.x)
    x, y = series.x[order], np.maximum.accumulate(series.y[order])
    inside = bool(y[0] <= target <= y[-1])
    if target >= y[-1]:
        dose = float(x[-1])
    else:
        j = int(np.searchsorted(y, target))
        if j == 0:
            dose = float(target / y[0] * x[0])          # below the first point: through the origin
        else:
            x0, x1, y0, y1 = x[j - 1], x[j], y[j - 1], y[j]
            dose = float(x0 + (target - y0) * (x1 - x0) / max(y1 - y0, 1e-300))
    return dict(dose_mJ_cm2=dose, inside_calibration_range=inside)


def first_max_dn1(K: float, plan: dict) -> float:
    """Largest dn1 whose Bragg-matched efficiency is still on the rising branch,
    eta = sin^2(pi dn1 T / (lambda cos theta_B)) < 1 (two-wave theory at the
    probe wavelength). Above it, one efficiency reading has two dn1 values."""
    lam = float(plan["readout_wavelength_um"])
    n0, T = float(plan["n0"]), float(plan["thickness_um"])
    s = lam * K / (4.0 * math.pi * n0)                  # sin theta_B inside the film
    return lam * math.sqrt(max(1.0 - s * s, 0.0)) / (2.0 * T)


def resolve_targets(K: float, plan: dict, base: dict, intensity: float, cure: bool,
                    dark: float) -> dict:
    """Targets in absolute dn1. `fraction_of_max` is relative to the best-fit
    model's dn1 at this K, V = 1 and the plan's largest dose."""
    dmax = float(plan["design_grid"]["dose_max_mJ_cm2"])
    ref = float(dn1_at([base], [(K, dmax, 1.0)], intensity, cure, dark)[0, 0])
    out = {}
    for label, spec in plan["targets"].items():
        if "dn1" in spec:
            out[label] = float(spec["dn1"])
        else:
            out[label] = float(spec["fraction_of_max"]) * ref
    return out


def mil_design(K: float, target: float, sets: list[dict], plan: dict, intensity: float,
               cure: bool, dark: float) -> dict:
    """The grid point with the smallest posterior-median relative miss.

    Ties (within 1e-9) go to visibility 1, then to the smaller dose: the
    simplest exposure a laboratory can set."""
    g = plan["design_grid"]
    doses = np.geomspace(float(g["dose_min_mJ_cm2"]), float(g["dose_max_mJ_cm2"]),
                         int(g.get("n_dose", 25)))
    Vs = [float(v) for v in g.get("visibilities", [0.4, 0.6, 0.8, 1.0])]
    pts = [(K, float(d), V) for V in Vs for d in doses]
    D = dn1_at(sets, pts, intensity, cure, dark)
    miss = np.median(np.abs(D - target) / target, axis=0)
    key = [(round(float(m), 9), -V, d) for m, (_, d, V) in zip(miss, pts)]
    j = min(range(len(pts)), key=lambda i: key[i])
    return dict(dose_mJ_cm2=pts[j][1], visibility=pts[j][2],
                predicted_median_rel_miss=float(miss[j]))


def describe(K, dose, V, target, base, sets, intensity, cure, dark) -> dict:
    pt = float(dn1_at([base], [(K, dose, V)], intensity, cure, dark)[0, 0])
    draws = dn1_at(sets, [(K, dose, V)], intensity, cure, dark)[:, 0]
    return dict(dose_mJ_cm2=float(dose), visibility=float(V),
                exposure_time_s=float(dose / intensity),
                beam_ratio=beam_ratio(V),
                predicted_dn1=pt, predicted_band95=band(draws),
                predicted_rel_miss=float(abs(pt - target) / target),
                predicted_median_rel_miss=float(np.median(np.abs(draws - target) / target)))


def beam_ratio(V: float) -> float:
    """I1/I2 (>= 1) that gives visibility V for equal polarizations."""
    if V >= 1.0:
        return 1.0
    r = (1.0 + math.sqrt(1.0 - V * V)) / V
    return float(r * r)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def is_committed(path: str) -> bool:
    try:
        subprocess.run(["git", "ls-files", "--error-unmatch", path], cwd=fm.CODE,
                       check=True, capture_output=True)
        return True
    except Exception:
        return False


def make_plan(fit: dict, plan: dict, series_dir: str | None = None,
              max_draws: int | None = 200) -> dict:
    mc = plan.get("fit_group") or plan["medium_config"]
    if mc not in fit.get("media", {}):
        raise SystemExit(f"fit JSON has no medium {mc!r}; run fit_multidataset.py on the "
                         f"Step 1 calibration series first")
    res = fit["media"][mc]
    base, sets = posterior_sets(res, max_draws)
    I = float(plan["intensity_total_mW_cm2"])
    cure = plan.get("readout", "after_cure") == "after_cure"
    dark = plan.get("dark_time_s")
    dark = math.inf if dark is None else float(dark)
    K1, K2 = float(plan["K1_rad_per_um"]), float(plan["K2_rad_per_um"])

    series, _ = fm.load_series(series_dir or os.path.join(fm.CODE, plan["calibration_dir"]))
    cal = [s for s in series if s.name == plan["calibration_series"]]
    if not cal:
        raise SystemExit(f"calibration series {plan['calibration_series']!r} not found or not valid")
    lin = linear_slope(cal[0], int(plan.get("linear_fit_points", 3)))

    out = dict(script="experiments/plan_recording.py", git_commit=fm._git_commit(),
               fit_group=mc, n_posterior_draws=len(sets), intensity_total_mW_cm2=I,
               readout="after_cure" if cure else "real_time", dark_time_s=dark,
               K1_rad_per_um=K1, K2_rad_per_um=K2, linear_calibration=lin,
               plan=plan, checks=[])

    # Cross-K prediction
    doses = [float(d) for d in plan["K2_doses_mJ_cm2"]]
    pt = dn1_at([base], [(K2, d, 1.0) for d in doses], I, cure, dark)[0]
    D = dn1_at(sets, [(K2, d, 1.0) for d in doses], I, cure, dark)
    out["cross_k"] = [dict(dose_mJ_cm2=d, predicted_dn1=float(p), predicted_band95=band(D[:, i]))
                      for i, (d, p) in enumerate(zip(doses, pt))]

    # Design pairs
    tol = float(plan.get("control_tolerance_rel", 0.10))
    out["designs"] = []
    for K in (K1, K2):
        limit = first_max_dn1(K, plan)
        for label, t in resolve_targets(K, plan, base, I, cure, dark).items():
            if t >= limit:
                raise SystemExit(f"target {label} at K={K}: dn1 {t:.3g} is beyond the first "
                                 f"efficiency maximum ({limit:.3g}); lower it in the plan")
            m = mil_design(K, t, sets, plan, I, cure, dark)
            lin_dose = t / lin["slope_dn1_per_mJ_cm2"]
            look = lookup_dose(cal[0], t)
            entry = dict(K_rad_per_um=K, target_label=label, target_dn1=t,
                         first_max_dn1=limit,
                         mil=describe(K, m["dose_mJ_cm2"], m["visibility"], t, base, sets, I, cure, dark),
                         linear=describe(K, lin_dose, 1.0, t, base, sets, I, cure, dark),
                         lookup=dict(describe(K, look["dose_mJ_cm2"], 1.0, t, base, sets, I, cure, dark),
                                     inside_calibration_range=look["inside_calibration_range"]))
            # Power check: can the readout tell the designs apart? Predicted
            # difference in miss against twice the expected measurement error.
            err = float(plan.get("expected_measurement_error_rel", 0.05))
            for other in ("linear", "lookup"):
                diff = abs(entry[other]["predicted_rel_miss"] - entry["mil"]["predicted_rel_miss"])
                entry[f"discriminable_vs_{other}"] = bool(diff > 2.0 * err)
            if label != plan.get("control_label", "low") and not entry["discriminable_vs_linear"]:
                out["checks"].append(
                    f"underpowered: at K={K}, target '{label}', the model predicts MIL and linear "
                    f"misses that differ by less than twice the expected measurement error "
                    f"({2 * err:.0%}); move the target or reduce the error before the tag")
            out["designs"].append(entry)
            if label == plan.get("control_label", "low") and \
                    abs(entry["linear"]["predicted_rel_miss"] - entry["mil"]["predicted_rel_miss"]) > tol:
                out["checks"].append(
                    f"control target '{label}' at K={K}: the model already predicts the linear "
                    f"design misses by {entry['linear']['predicted_rel_miss']:.0%} against "
                    f"{entry['mil']['predicted_rel_miss']:.0%}; it is not a control. Lower it.")

    # Reciprocity
    r = plan.get("reciprocity")
    if r:
        dose = float(r["dose_mJ_cm2"])
        ia, ib = (float(x) for x in r["intensities_total_mW_cm2"])
        va = dn1_at([base] + sets, [(K1, dose, 1.0)], ia, cure, dark)[:, 0]
        vb = dn1_at([base] + sets, [(K1, dose, 1.0)], ib, cure, dark)[:, 0]
        ratio = vb / va
        out["reciprocity"] = dict(dose_mJ_cm2=dose, intensities_total_mW_cm2=[ia, ib],
                                  predicted_ratio=float(ratio[0]),
                                  predicted_ratio_band95=band(ratio[1:]),
                                  gamma=float(base["gamma"]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fit", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--max-draws", type=int, default=200)
    args = ap.parse_args(argv)
    if os.path.exists(args.out) and is_committed(args.out):
        raise SystemExit(f"{args.out} is committed: the predictions are on record. Changing them "
                         "needs a dated amendment in docs/recording_protocol.md and a deliberate "
                         "`git rm`, not a rerun.")
    with open(args.fit) as f:
        fit = json.load(f)
    with open(args.plan) as f:
        plan = yaml.safe_load(f)
    out = make_plan(fit, plan, max_draws=args.max_draws)
    for c in out["checks"]:
        print(f"[plan_recording] CHECK: {c}")
    for d in out["designs"]:
        print(f"  K={d['K_rad_per_um']:.2f} {d['target_label']:>5} dn1={d['target_dn1']:.3g}: "
              f"MIL {d['mil']['dose_mJ_cm2']:.3g} mJ/cm2 V={d['mil']['visibility']:.2f} "
              f"(miss {d['mil']['predicted_rel_miss']:.0%}); linear {d['linear']['dose_mJ_cm2']:.3g} "
              f"mJ/cm2 (miss {d['linear']['predicted_rel_miss']:.0%})")
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {paths.display(args.out)}. Commit it and tag wp5-preregistered "
          "before the first test exposure.")
    return out


if __name__ == "__main__":
    main()
