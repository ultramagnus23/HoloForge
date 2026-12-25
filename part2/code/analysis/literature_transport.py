"""
L1 tier summary: the headline cells with published transport parameters.

For each headline cell (period, budget) it reports the paired gain
MIL - BSGD (PSNR_si, dB) at the nominal medium (from results/M1) next to the
same cell with D0 and sigma at published values (results/L1), plus the
stronger baselines GPC and SAT against BSGD, so a reader sees whether the
headline survives once the two out-of-range parameters are replaced.

Writes results/summary/literature_transport.json. Missing jobs are listed,
never filled in.

Usage: python analysis/literature_transport.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "experiments"))

import paths  # noqa: E402
import manifest as mf  # noqa: E402

OUT = os.path.join(paths.summary_dir(), "literature_transport.json")


def load_tier(tier: str) -> dict:
    """config_hash -> {method: [psnr per seed]}, plus the config."""
    out = {}
    for d in glob.glob(os.path.join(paths.results_root(), tier, "*")):
        for f in glob.glob(os.path.join(d, "*_seed*.json")):
            with open(f) as fh:
                r = json.load(fh)
            e = out.setdefault(r["config_hash"], dict(config=r["config"], psnr={}))
            e["psnr"].setdefault(r["method_id"], []).append(float(r["psnr"]))
    return out


def _cell_key(cfg: dict) -> tuple:
    return (int(cfg["target"]["period_px"]), float(cfg["contrast_cap"]))


def _mean(v):
    return sum(v) / len(v) if v else None


def gains(entry: dict) -> dict:
    p = entry["psnr"]
    b = _mean(p.get("BSGD", []))
    out = {}
    for m in ("MIL", "GPC", "SAT"):
        v = _mean(p.get(m, []))
        out[f"{m}_minus_BSGD_dB"] = None if (v is None or b is None) else v - b
    return out


def summarize() -> dict:
    l1, m1 = load_tier("L1"), load_tier("M1")
    nominal = {}
    for e in m1.values():
        if e["config"]["medium"] == mf.DEFAULT_MEDIUM:
            nominal[_cell_key(e["config"])] = e
    rows, missing = [], []
    expected = {(j["config"]["transport_source"], _cell_key(j["config"])) for j in mf.build_L1_jobs()}
    found = set()
    for e in l1.values():
        src = e["config"].get("transport_source")
        key = _cell_key(e["config"])
        found.add((src, key))
        nom = nominal.get(key)
        rows.append(dict(transport_source=src, period_px=key[0], budget=key[1],
                         K_rad_per_um=e["config"]["K_nominal"],
                         D0=e["config"]["medium"]["D0"], sigma=e["config"]["medium"]["sigma"],
                         published=gains(e), nominal=gains(nom) if nom else None,
                         methods_present=sorted(e["psnr"])))
    missing = sorted(f"{s} period {k[0]} px, Bc {k[1]}" for s, k in expected - found)
    rows.sort(key=lambda r: (r["transport_source"], r["budget"]))
    return dict(script="analysis/literature_transport.py", cells=rows, missing=missing,
                note="paired gain = seed-mean PSNR_si(method) - seed-mean PSNR_si(BSGD); "
                     "positive favours the method")


def main():
    out = summarize()
    for r in out["cells"]:
        g, n = r["published"], r["nominal"] or {}
        f = lambda v: "n/a" if v is None else f"{v:+.2f}"
        print(f"{r['transport_source']:>17} K={r['K_rad_per_um']:.2f} Bc={r['budget']:.0f}: "
              f"MIL-BSGD {f(g['MIL_minus_BSGD_dB'])} dB (nominal {f(n.get('MIL_minus_BSGD_dB'))}); "
              f"GPC {f(g['GPC_minus_BSGD_dB'])}, SAT {f(g['SAT_minus_BSGD_dB'])}")
    for m in out["missing"]:
        print(f"  missing: {m}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {paths.display(OUT)}")
    return out


if __name__ == "__main__":
    main()
