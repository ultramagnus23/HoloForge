r"""
v3_numbers.py -- macros for the JOSA B resubmission (revision v3, WP6).

Called by scripts/make_numbers_tex.py. Every macro the revised manuscript and
the response letter need from WP0 to WP5 is emitted here, from the result file
that work package writes. When that file does not exist yet, the macro is
emitted as [PENDING] (red in the PDF), never filled in by hand, and
make_submission_package.py refuses to build while any [PENDING] reaches a PDF.

Inputs (all relative to part2/code/):

  WP1  results_multidataset_fit.json          experiments/fit_multidataset.py
  WP0  data/literature/*.yaml + *.csv          digitizing check, Fig. 5 vs Tables
  WP2  results_cross_k_prediction.json        experiments/predict_cross_k.py
  WP3  results_reciprocity.json               experiments/fit_reciprocity.py
  L1   results/summary/literature_transport.json  analysis/literature_transport.py
  WP4  results/summary/posterior_gain.json    NOT WRITTEN YET (see below)
  WP5  results_recording.json                 experiments/analyze_recording.py

WP4 schema expected here (the aggregator that writes it does not exist yet;
analysis/aggregate.py must gain it when the P1 tier is added):

  {"n_draws_per_group": {"<fit_group>": int, ...},
   "n_seeds": int,
   "reduced_draw": bool,            # true for the laptop pass-1 estimate
   "cells": [{"K_rad_per_um": float, "budget": float, ...}, ...],
   "pooled": {"median_gain_dB": float, "ci95_dB": [lo, hi],
              "frac_draws_mil_wins": float}}
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
import paths  # noqa: E402

LIT = os.path.join(paths.data_root(), "literature")

PENDING = r"\textcolor{red}{[PENDING]}"
_TAG = {"wp": ""}  # which work package a pending macro waits on, shown in the PDF


def _macro(name: str, value) -> str:
    body = value
    if value is None:
        body = r"\textcolor{red}{[PENDING " + _TAG["wp"] + "]}" if _TAG["wp"] else PENDING
    return f"\\newcommand{{\\{name}}}{{{body}}}\n"


def _load(rel: str):
    p = paths.result_json(rel)   # an absolute path passes through unchanged
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def _f(v, spec=".2f"):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, spec)


def _pct(v, spec=".0f"):
    return None if v is None else format(100.0 * v, spec)


def _sys_constants():
    """SYS_INTENSITY and SYS_YSCALE as written in fit_multidataset.py. Read
    from the source text so this script does not import the fitter."""
    path = os.path.join(ROOT, "experiments", "fit_multidataset.py")
    try:
        txt = open(path, encoding="utf-8").read()
        si = float(re.search(r"^SYS_INTENSITY\s*=\s*([0-9.]+)", txt, re.M).group(1))
        sy = float(re.search(r"^SYS_YSCALE\s*=\s*([0-9.]+)", txt, re.M).group(1))
        return si, sy
    except Exception:
        return None, None


def _digitize_check():
    """Median |relative difference| between each Gleeson Fig. 5 series and
    its Table 6/8 twin (YAML key duplicate_of), pooled over both media.
    None until both members of at least one pair exist."""
    try:
        import yaml
    except ImportError:
        return None, 0
    rel = []
    for fn in sorted(os.listdir(LIT)):
        if not fn.endswith(".yaml"):
            continue
        name = fn[:-5]
        try:
            meta = yaml.safe_load(open(os.path.join(LIT, fn))) or {}
        except Exception:
            continue
        other = meta.get("duplicate_of")
        if not other:
            continue
        a_csv, b_csv = (os.path.join(LIT, n + ".csv") for n in (name, other))
        b_yaml = os.path.join(LIT, other + ".yaml")
        if not (os.path.exists(a_csv) and os.path.exists(b_csv) and os.path.exists(b_yaml)):
            continue
        mb = yaml.safe_load(open(b_yaml)) or {}
        try:
            ma, mbm = float(meta.get("y_multiplier", 1.0)), float(mb.get("y_multiplier", 1.0))
        except (TypeError, ValueError):
            continue
        A = [(float(r["x"]), float(r["y"]) * ma) for r in csv.DictReader(open(a_csv))]
        B = [(float(r["x"]), float(r["y"]) * mbm) for r in csv.DictReader(open(b_csv))]
        for xa, ya in A:
            xb, yb = min(B, key=lambda p: abs(p[0] - xa))
            if abs(xb - xa) <= 0.03 * abs(xa) and yb != 0:
                rel.append(abs(ya - yb) / abs(yb))
    if not rel:
        return None, 0
    rel.sort()
    n = len(rel)
    med = rel[n // 2] if n % 2 else 0.5 * (rel[n // 2 - 1] + rel[n // 2])
    return med, n


def _wp1(L):
    d = _load("results_multidataset_fit.json")
    names = ("NMeasuredSeries", "NMedia", "NFitGroups", "NSpatialFreq", "NPapers",
             "NBootResamples", "MultiNRMSEMin", "MultiNRMSEMax", "MultiNRMSEMedian",
             "NConstrainedParams", "NUnconstrainedParams", "NComparisonSeries",
             "BayfolGroupDnMaxRatio")
    if not d or not d.get("media"):
        for n in names:
            L.append(_macro(n, None))
        return
    meas = [s for s in d["datasets"] if s["data_kind"] in ("measurement", "table_transcription")]
    comp = [s for s in d["datasets"] if s["data_kind"] == "model_output"]
    Ks, nrmse = set(), []
    n_con = n_un = 0
    for g in d["media"].values():
        for s in g["series"]:
            nrmse.append(s["nrmse"])
            if s.get("K") is not None:
                Ks.add(round(s["K"], 1))
            elif s.get("x_quantity") == "spatial_frequency":
                Ks.update(round(2 * math.pi * x / 1000.0, 1) for x in s["x"])
        cls = g["identifiability"]["classification"]
        n_con += sum(v == "constrained" for v in cls.values())
        n_un += sum(v == "not constrained" for v in cls.values())
    nrmse.sort()
    L.append(_macro("NMeasuredSeries", str(sum(len(g["series"]) for g in d["media"].values()))))
    L.append(_macro("NMedia", str(len({s["medium_config"] for s in meas}))))
    L.append(_macro("NFitGroups", str(len(d["media"]))))
    L.append(_macro("NSpatialFreq", str(len(Ks))))
    L.append(_macro("NPapers", str(len({s["source_doi"] for s in meas}))))
    L.append(_macro("NBootResamples", str(d.get("n_boot"))))
    L.append(_macro("MultiNRMSEMin", _f(nrmse[0])))
    L.append(_macro("MultiNRMSEMax", _f(nrmse[-1])))
    L.append(_macro("MultiNRMSEMedian", _f(nrmse[len(nrmse) // 2])))
    L.append(_macro("NConstrainedParams", str(n_con)))
    L.append(_macro("NUnconstrainedParams", str(n_un)))
    L.append(_macro("NComparisonSeries", str(len(comp))))
    # Fitted dn_max spread across fit groups that share the bayfol medium config
    # (Gleeson BMS, Zanutta, Bruder). Replaces the old two-curve BayfolDnMaxRatio
    # as the justification for the dn_max sweep range.
    bay = [g["params"]["dn_max"] for g in d["media"].values()
           if g.get("medium_config") == "bayfol" and g.get("params", {}).get("dn_max")]
    L.append(_macro("BayfolGroupDnMaxRatio",
                    _f(max(bay) / min(bay), ".1f") if len(bay) >= 2 else None))


def _wp2(L):
    d = _load("results_cross_k_prediction.json")
    names = ("CrossKMode", "CrossKNHeldOut", "CrossKFracInside", "CrossKMedErr",
             "CrossKFracInsidePublished", "CrossKMedErrPublished")
    if not d or not d.get("media"):
        for n in names:
            L.append(_macro(n, None))
        return
    modes = {g["mode"] for g in d["media"].values()}
    mode_text = {"growth_to_spatial_frequency": "growth curves to saturated $n_1$",
                 "across_series_fallback": "across measured series"}
    L.append(_macro("CrossKMode", "; ".join(mode_text.get(m, m) for m in sorted(modes))))

    def pooled(hold):
        pts = [p for g in d["media"].values() if hold in g
               for s in g[hold]["prediction"]["series"] for p in s["points"]
               if not p["in_training_K"]]
        if not pts:
            return None, None, 0
        errs = sorted(abs(p["rel_error"]) for p in pts)
        n = len(errs)
        med = errs[n // 2] if n % 2 else 0.5 * (errs[n // 2 - 1] + errs[n // 2])
        return sum(p["inside_band"] for p in pts) / n, med, n

    fi, me, n = pooled("prior")
    L.append(_macro("CrossKNHeldOut", str(n) if n else None))
    L.append(_macro("CrossKFracInside", _pct(fi)))
    L.append(_macro("CrossKMedErr", _pct(me)))
    fi, me, _ = pooled("published")
    L.append(_macro("CrossKFracInsidePublished", _pct(fi)))
    L.append(_macro("CrossKMedErrPublished", _pct(me)))


def _wp3(L):
    d = _load("results_reciprocity.json")
    names = ("GammaFit", "GammaCILo", "GammaCIHi", "GammaOneVerdict", "GammaOneNRMSECost")
    if not d or not d.get("media"):
        for n in names:
            L.append(_macro(n, None))
        return
    # One constant-dose dataset (Zanutta 2016) is expected; if there are
    # several fit groups, report the first and say so in the build log.
    if len(d["media"]) > 1:
        print("[v3_numbers] WARNING: several reciprocity fit groups; macros use the first")
    s = next(iter(d["media"].values()))["summary"]
    L.append(_macro("GammaFit", _f(s["gamma_fit"])))
    L.append(_macro("GammaCILo", _f(s["gamma_ci95"][0])))
    L.append(_macro("GammaCIHi", _f(s["gamma_ci95"][1])))
    L.append(_macro("GammaOneVerdict", "inside" if s["gamma_1_inside_ci95"] else "outside"))
    L.append(_macro("GammaOneNRMSECost",
                    _f(max(c["nrmse_cost_of_gamma_1"] for c in s["per_series"]))))


def _l1(L):
    d = _load(os.path.join(paths.summary_dir(), "literature_transport.json"))
    names = ("LOneNCells", "LOneNPositive", "LOneGainMin", "LOneGainMax", "LOneNMissing")
    if not d or not d.get("cells"):
        for n in names:
            L.append(_macro(n, None))
        return
    g = [c["published"]["MIL_minus_BSGD_dB"] for c in d["cells"]
         if c["published"]["MIL_minus_BSGD_dB"] is not None]
    L.append(_macro("LOneNCells", str(len(g))))
    L.append(_macro("LOneNPositive", str(sum(v > 0 for v in g))))
    L.append(_macro("LOneGainMin", _f(min(g)) if g else None))
    L.append(_macro("LOneGainMax", _f(max(g)) if g else None))
    L.append(_macro("LOneNMissing", str(len(d.get("missing", [])))))


def _wp4(L):
    d = _load(os.path.join(paths.summary_dir(), "posterior_gain.json"))
    names = ("NPosteriorDraws", "PostNSeeds", "PostFracWin", "PostMedianGain",
             "PostGainCILo", "PostGainCIHi", "PostEstimateKind")
    if not d:
        for n in names:
            L.append(_macro(n, None))
        return
    nd = d["n_draws_per_group"]
    L.append(_macro("NPosteriorDraws", str(min(nd.values())) if nd else None))
    L.append(_macro("PostNSeeds", str(d.get("n_seeds"))))
    p = d["pooled"]
    L.append(_macro("PostFracWin", _pct(p["frac_draws_mil_wins"])))
    L.append(_macro("PostMedianGain", _f(p["median_gain_dB"])))
    L.append(_macro("PostGainCILo", _f(p["ci95_dB"][0])))
    L.append(_macro("PostGainCIHi", _f(p["ci95_dB"][1])))
    L.append(_macro("PostEstimateKind",
                    "a reduced-draw estimate" if d.get("reduced_draw") else "the full posterior"))


def _wp5(L):
    d = _load("results_recording.json")
    names = ("RecMILWins", "RecNPairs", "RecVerdict", "RecCrossKFracInside",
             "RecCrossKMedErr", "RecCrossKVerdict", "RecLookupWinsKTwo", "RecLookupVerdict")
    m = (d or {}).get("macros", {})
    for n in names:
        v = m.get(n)
        if n in ("RecCrossKFracInside", "RecCrossKMedErr"):
            v = _pct(v)
        L.append(_macro(n, None if v is None else str(v)))


def build_v3_macros() -> str:
    L = ["\n% --- Revision v3 (JOSA B): WP0-WP5 macros, scripts/v3_numbers.py ---\n"]
    _TAG["wp"] = "WP1"
    si, sy = _sys_constants()
    L.append(_macro("SysIntensityPct", _pct(si)))
    L.append(_macro("SysYScalePct", _pct(sy)))
    _TAG["wp"] = "WP0"
    med, n = _digitize_check()
    L.append(_macro("DigitizeMedianPct", _pct(med, ".1f")))
    L.append(_macro("DigitizeNPoints", str(n) if n else None))
    tags = {_wp1: "WP1", _wp2: "WP2", _wp3: "WP3", _l1: "L1", _wp4: "WP4", _wp5: "WP5"}
    for part in (_wp1, _wp2, _wp3, _l1, _wp4, _wp5):
        _TAG["wp"] = tags[part]
        try:
            part(L)
        except Exception as e:  # a malformed result file must not fake a number
            print(f"[v3_numbers] WARNING: {part.__name__} failed ({e}); its macros stay PENDING")
    return "".join(L)


if __name__ == "__main__":
    tex = build_v3_macros()
    print(tex)
    print(f"{tex.count('[PENDING')} v3 macros PENDING")
