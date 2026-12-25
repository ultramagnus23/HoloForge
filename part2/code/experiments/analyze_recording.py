"""
WP5, Steps 5 and 6 of docs/recording_protocol.md: apply the pre-registered
analysis and pass/fail rules to the test exposures.

Inputs (all in --data-dir, default data/recording/)
  sample_key.csv   one row per sample, written when the samples are coded,
                   before any readout:
                     sample_code, kind (design | crossk | reciprocity),
                     K_rad_per_um, target_label, design (mil | linear),
                     replicate, dose_mJ_cm2, intensity_total_mW_cm2,
                     excluded (0 | 1), exclusion_reason
                   `excluded` may only be set for a reason logged before the
                   sample's readout (protocol section 4).
  readings.csv     sample_code, reading (1, 2, 3, ...), and either dn1
                   (already extracted, e.g. by the beam-propagation readout
                   for thin gratings) or eta (Bragg-matched first-order
                   efficiency, corrected for absorption and Fresnel loss)
  --plan-json      results_recording_plan.json, as committed before Step 5

Output  results_recording.json, with a `macros` block for numbers.tex
(wiring into scripts/make_numbers_tex.py is part of WP6).

Rules (protocol section 6; fixed by the wp5-preregistered tag):
  primary      design pairs at the non-control targets. Supports: MIL wins
               >= 7 of 8. Against: MIL wins <= 4 of 8, or MIL's median miss
               is larger than the linear design's. Otherwise inconclusive. A
               tie counts as a loss for MIL. With fewer than 8 pairs (an
               exclusion), the rule is applied as a one-sided sign test
               (p <= 0.05 supports; wins <= n/2 is against), and the
               deviation is written into the result.
  control      the control-target pairs should miss alike. If MIL wins all or
               none of them, the primary result carries a bias caveat.
  cross-K      fraction of K2 points inside the plan's 95% band, widened by
               1.96 x the relative measurement error; supports at >= 75%
               with a median relative error within +-20%, against below 50%
               or beyond +-40%.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import numpy as np

import fit_multidataset as fm
import paths
import thin_grating_readout as tgr

DATA_DIR = os.path.join(paths.data_root(), "recording")
PLAN = paths.result_json("results_recording_plan.json")
OUT = paths.result_json("results_recording.json")
KOGELNIK_MIN_Q = 10.0
ORDER_COLUMNS = {-2: "eta_m2", -1: "eta_m1", 0: "eta_0", 1: "eta_p1", 2: "eta_p2"}


def kogelnik_dn1(eta: float, K: float, plan: dict) -> float:
    """dn1 from Bragg-matched first-order efficiency of a lossless unslanted
    transmission grating, eta = sin^2(pi dn1 T / (lambda cos theta_B)), on the
    rising branch (the plan keeps every target below the first maximum).
    Refused for thin gratings, where several orders carry power."""
    lam, n0, T = (float(plan[k]) for k in ("readout_wavelength_um", "n0", "thickness_um"))
    Lam = 2.0 * math.pi / K
    Q = 2.0 * math.pi * lam * T / (n0 * Lam * Lam)
    if Q < KOGELNIK_MIN_Q:
        raise ValueError(f"K={K}: Klein-Cook Q={Q:.1f} < {KOGELNIK_MIN_Q}; two-wave theory does "
                         "not hold, give dn1 from the beam-propagation readout instead of eta")
    s = lam * K / (4.0 * math.pi * n0)
    cos_b = math.sqrt(1.0 - s * s)
    eta = min(max(float(eta), 0.0), 1.0)
    return math.asin(math.sqrt(eta)) * lam * cos_b / (math.pi * T)


def sign_test_p(wins: int, n: int) -> float:
    """One-sided P(X >= wins) for X ~ Binomial(n, 1/2)."""
    return float(sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n)


def _read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_samples(data_dir: str, plan: dict, dn1_search_max: float = 0.05) -> dict:
    """sample_code -> key row plus mean dn1 over its readings.

    Per reading, dn1 comes from (in this order) a `dn1` column, the order
    efficiencies `eta_m2 .. eta_p2` at normal incidence (thin-grating BPM
    readout, any Q), or a Bragg-matched `eta` (Kogelnik, Q >= 10 only)."""
    key = {r["sample_code"]: r for r in _read_csv(os.path.join(data_dir, "sample_key.csv"))}
    readings: dict[str, list[float]] = {}
    for r in _read_csv(os.path.join(data_dir, "readings.csv")):
        code = r["sample_code"]
        if code not in key:
            raise SystemExit(f"readings.csv names {code!r}, which is not in sample_key.csv")
        K = float(key[code]["K_rad_per_um"])
        orders = {m: r.get(c) for m, c in ORDER_COLUMNS.items() if r.get(c) not in (None, "")}
        if r.get("dn1") not in (None, ""):
            v = float(r["dn1"])
        elif orders:
            v = tgr.dn1_from_orders({m: float(e) for m, e in orders.items()}, K,
                                    float(plan["thickness_um"]), float(plan["readout_wavelength_um"]),
                                    float(plan["n0"]), dn1_max=dn1_search_max)["dn1"]
        else:
            v = kogelnik_dn1(float(r["eta"]), K, plan)
        readings.setdefault(code, []).append(v)
    out = {}
    for code, row in key.items():
        vals = readings.get(code, [])
        out[code] = dict(row, dn1=float(np.mean(vals)) if vals else None, n_readings=len(vals),
                         excluded=str(row.get("excluded", "0")).strip() in ("1", "true", "True"))
    return out


def relative_measurement_error(samples: dict) -> float | None:
    """Pooled relative SD from exposures made twice (same kind, K, target,
    design): for each pair r = (a - b) / mean, s = sqrt(mean(r^2) / 2)."""
    groups: dict[tuple, list[float]] = {}
    for s in samples.values():
        if s["excluded"] or s["dn1"] is None or s["kind"] != "design":
            continue
        groups.setdefault((s["K_rad_per_um"], s["target_label"], s["design"]), []).append(s["dn1"])
    r = [(v[0] - v[1]) / (0.5 * (v[0] + v[1])) for v in groups.values() if len(v) >= 2 and sum(v[:2]) > 0]
    return float(math.sqrt(np.mean(np.square(r)) / 2.0)) if r else None


def design_pairs(samples: dict, plan: dict, other: str = "linear") -> list[dict]:
    """One pair per (K, target, replicate) with MIL and `other` measured."""
    targets = {(round(d["K_rad_per_um"], 4), d["target_label"]): d["target_dn1"] for d in plan["designs"]}
    by = {}
    for s in samples.values():
        if s["kind"] != "design" or s["excluded"] or s["dn1"] is None:
            continue
        k = (round(float(s["K_rad_per_um"]), 4), s["target_label"], s["replicate"])
        by.setdefault(k, {})[s["design"]] = s["dn1"]
    pairs = []
    for (K, label, rep), d in sorted(by.items()):
        if "mil" not in d or other not in d:
            continue
        t = targets[(K, label)]
        mm, ml = abs(d["mil"] - t) / t, abs(d[other] - t) / t
        pairs.append(dict(K_rad_per_um=K, target_label=label, replicate=rep, target_dn1=t,
                          other=other, dn1_mil=d["mil"], dn1_other=d[other], miss_mil=mm,
                          miss_linear=ml, miss_other=ml, mil_wins=bool(mm < ml)))
    return pairs


def primary_verdict(pairs: list[dict], n_expected: int = 8) -> dict:
    n = len(pairs)
    wins = sum(p["mil_wins"] for p in pairs)
    med_mil = float(np.median([p["miss_mil"] for p in pairs])) if pairs else float("nan")
    med_lin = float(np.median([p["miss_linear"] for p in pairs])) if pairs else float("nan")
    p = sign_test_p(wins, n) if n else float("nan")
    deviation = None
    if n == n_expected:
        if wins <= 4 or med_mil > med_lin:
            verdict = "against"
        elif wins >= 7:
            verdict = "supports"
        else:
            verdict = "inconclusive"
    else:
        deviation = (f"{n} of the {n_expected} pre-registered pairs available; rule applied as a "
                     "one-sided sign test")
        if n == 0 or wins <= n / 2 or med_mil > med_lin:
            verdict = "against" if n else "no data"
        elif p <= 0.05:
            verdict = "supports"
        else:
            verdict = "inconclusive"
    return dict(n_pairs=n, mil_wins=wins, sign_test_p=p, median_miss_mil=med_mil,
                median_miss_linear=med_lin, verdict=verdict, deviation=deviation)


def control_check(pairs: list[dict]) -> dict:
    n = len(pairs)
    wins = sum(p["mil_wins"] for p in pairs)
    biased = n >= 2 and wins in (0, n)
    return dict(n_pairs=n, mil_wins=wins,
                median_miss_mil=float(np.median([p["miss_mil"] for p in pairs])) if n else None,
                median_miss_linear=float(np.median([p["miss_linear"] for p in pairs])) if n else None,
                biased=biased,
                note=("one design won every control pair: the comparison may be biased, and the "
                      "primary result is reported with that caveat") if biased else None)


def cross_k(samples: dict, plan: dict, s_rel: float | None) -> dict:
    pred = {round(p["dose_mJ_cm2"], 6): p for p in plan["cross_k"]}
    widen = 1.96 * (s_rel or 0.0)
    pts = []
    for s in samples.values():
        if s["kind"] != "crossk" or s["excluded"] or s["dn1"] is None:
            continue
        p = pred.get(round(float(s["dose_mJ_cm2"]), 6))
        if p is None:
            raise SystemExit(f"cross-K sample {s['sample_code']} at dose {s['dose_mJ_cm2']} "
                             "has no pre-registered prediction")
        lo, hi = p["predicted_band95"]
        lo, hi = lo * (1 - widen), hi * (1 + widen)
        pts.append(dict(sample_code=s["sample_code"], dose_mJ_cm2=float(s["dose_mJ_cm2"]),
                        dn1=s["dn1"], predicted_dn1=p["predicted_dn1"], band95_widened=[lo, hi],
                        inside=bool(lo <= s["dn1"] <= hi),
                        rel_error=(p["predicted_dn1"] - s["dn1"]) / s["dn1"]))
    if not pts:
        return dict(n_points=0, verdict="no data", points=[])
    frac = float(np.mean([q["inside"] for q in pts]))
    med = float(np.median([q["rel_error"] for q in pts]))
    if frac >= 0.75 and abs(med) <= 0.20:
        verdict = "supports"
    elif frac < 0.50 or abs(med) > 0.40:
        verdict = "against"
    else:
        verdict = "inconclusive"
    return dict(n_points=len(pts), frac_inside=frac, median_rel_error=med, verdict=verdict,
                band_widening_rel=widen, points=pts)


def reciprocity(samples: dict, plan: dict) -> dict | None:
    r = plan.get("reciprocity")
    rows = [s for s in samples.values() if s["kind"] == "reciprocity" and not s["excluded"]
            and s["dn1"] is not None]
    if not r or not rows:
        return None
    ia, ib = r["intensities_total_mW_cm2"]
    a = [s["dn1"] for s in rows if math.isclose(float(s["intensity_total_mW_cm2"]), ia)]
    b = [s["dn1"] for s in rows if math.isclose(float(s["intensity_total_mW_cm2"]), ib)]
    if not a or not b:
        return None
    return dict(measured_ratio=float(np.mean(b) / np.mean(a)), predicted_ratio=r["predicted_ratio"],
                predicted_ratio_band95=r["predicted_ratio_band95"], gamma_used=r["gamma"],
                note="input to WP3; no pass/fail threshold")


def secondary_lookup(pairs: list[dict], K2: float) -> dict:
    """MIL against the empirical lookup curve. At K1 the lookup is the data, so
    a tie is expected (reported, no verdict). At K2 the model's spatial-
    frequency dependence is what could help: supports if the one-sided sign
    test gives p <= 0.05 (6 of 6 pairs), against if MIL wins half or fewer."""
    k2 = [p for p in pairs if abs(p["K_rad_per_um"] - K2) < 1e-3]
    k1 = [p for p in pairs if abs(p["K_rad_per_um"] - K2) >= 1e-3]
    n, w = len(k2), sum(p["mil_wins"] for p in k2)
    pval = sign_test_p(w, n) if n else float("nan")
    verdict = ("no data" if n == 0 else "supports" if pval <= 0.05 else
               "against" if w <= n / 2 else "inconclusive")
    return dict(K2=dict(n_pairs=n, mil_wins=w, sign_test_p=pval, verdict=verdict),
                K1=dict(n_pairs=len(k1), mil_wins=sum(p["mil_wins"] for p in k1),
                        note="lookup is the K1 calibration data itself; a tie is expected"),
                pairs=pairs)


def analyze(plan: dict, data_dir: str) -> dict:
    tmax = max(d["target_dn1"] for d in plan["designs"])
    samples = load_samples(data_dir, plan["plan"], dn1_search_max=3.0 * tmax)
    s_rel = relative_measurement_error(samples)
    pairs = design_pairs(samples, plan)
    control = plan["plan"].get("control_label", "low")
    prim = [p for p in pairs if p["target_label"] != control]
    ctrl = [p for p in pairs if p["target_label"] == control]
    n_targets = len({d["target_label"] for d in plan["designs"]} - {control})
    n_K = len({d["K_rad_per_um"] for d in plan["designs"]})
    n_rep = int(plan["plan"].get("replicates", 2))
    primary = primary_verdict(prim, n_expected=n_targets * n_K * n_rep)
    ck = cross_k(samples, plan, s_rel)
    out = dict(script="experiments/analyze_recording.py", git_commit=fm._git_commit(),
               plan_git_commit=plan.get("git_commit"),
               relative_measurement_error=s_rel,
               excluded=[dict(sample_code=c, reason=s.get("exclusion_reason"))
                         for c, s in samples.items() if s["excluded"]],
               primary=primary, control=control_check(ctrl), pairs=pairs, cross_k=ck,
               secondary_lookup=secondary_lookup(design_pairs(samples, plan, other="lookup"),
                                                 float(plan["K2_rad_per_um"])),
               reciprocity=reciprocity(samples, plan))
    out["macros"] = dict(RecMILWins=primary["mil_wins"], RecNPairs=primary["n_pairs"],
                         RecVerdict=primary["verdict"],
                         RecCrossKFracInside=ck.get("frac_inside"),
                         RecCrossKMedErr=ck.get("median_rel_error"), RecCrossKVerdict=ck["verdict"],
                         RecLookupWinsKTwo=out["secondary_lookup"]["K2"]["mil_wins"],
                         RecLookupVerdict=out["secondary_lookup"]["K2"]["verdict"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan-json", default=PLAN)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    with open(args.plan_json) as f:
        plan = json.load(f)
    out = analyze(plan, args.data_dir)
    p, c = out["primary"], out["cross_k"]
    print(f"[analyze_recording] primary: MIL wins {p['mil_wins']} of {p['n_pairs']} "
          f"(sign test p={p['sign_test_p']:.3f}) -> {p['verdict'].upper()}"
          + (f"  [{p['deviation']}]" if p["deviation"] else ""))
    if out["control"]["note"]:
        print(f"[analyze_recording] control: {out['control']['note']}")
    if c["n_points"]:
        print(f"[analyze_recording] cross-K: {c['frac_inside']:.0%} inside, median error "
              f"{c['median_rel_error']:+.0%} -> {c['verdict'].upper()}")
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {paths.display(args.out)}")
    return out


if __name__ == "__main__":
    main()
