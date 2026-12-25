"""
WP4 summary: the design gain over the WP1 calibration posterior (tier P1).

For each (fit group, headline cell, posterior draw) it pairs the seed-mean
PSNR_si of MIL and BSGD designed and scored on that draw, and reports the
distribution of MIL - BSGD: per cell, per fit group and pooled over all
draws, as a median, a 95% interval (2.5 and 97.5 percentiles of the draws)
and the fraction of draws in which MIL beats BSGD. This is the distribution
the abstract's headline sentence is generated from (scripts/v3_numbers.py).

A draw counts only when both arms are present for it; missing jobs are listed,
never filled in. `reduced_draw` is true when fewer than P1_FULL_N_DRAWS draws
or fewer than 3 seeds per draw were run (the laptop pass-1 estimate).

Usage: python analysis/posterior_gain.py
Writes results/summary/posterior_gain.json.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "experiments"))

import paths  # noqa: E402

OUT = os.path.join(paths.summary_dir(), "posterior_gain.json")
P1_FULL_N_DRAWS = 50
P1_FULL_N_SEEDS = 3


def load_p1(results_root: str | None = None) -> dict:
    """(group, period_px, budget, draw) -> {"config": ..., "psnr": {method: [..]}}."""
    root = results_root or paths.results_root()
    out = {}
    for f in glob.glob(os.path.join(root, "P1", "*", "*_seed*.json")):
        with open(f) as fh:
            r = json.load(fh)
        c = r["config"]
        key = (c["posterior_group"], int(c["target"]["period_px"]), float(c["contrast_cap"]),
               int(c["posterior_draw"]))
        e = out.setdefault(key, dict(config=c, psnr={}, seeds={}))
        e["psnr"].setdefault(r["method_id"], []).append(float(r["psnr"]))
        e["seeds"].setdefault(r["method_id"], []).append(int(r["seed"]))
    return out


def _dist(g: list[float]) -> dict:
    a = np.asarray(g, float)
    return dict(n=int(a.size), median_gain_dB=float(np.median(a)),
                ci95_dB=[float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
                mean_gain_dB=float(a.mean()), frac_draws_mil_wins=float(np.mean(a > 0)))


def summarize(entries: dict) -> dict:
    paired, incomplete = [], []
    for key, e in sorted(entries.items()):
        p = e["psnr"]
        if not p.get("MIL") or not p.get("BSGD"):
            incomplete.append(f"{key[0]} period {key[1]} px Bc {key[2]:g} draw {key[3]}: "
                              f"has {sorted(p)}")
            continue
        paired.append(dict(group=key[0], period_px=key[1], budget=key[2], draw=key[3],
                           K_rad_per_um=float(e["config"]["K_nominal"]),
                           operating_dose_mJ_cm2=e["config"].get("operating_dose_mJ_cm2"),
                           gain_dB=float(np.mean(p["MIL"]) - np.mean(p["BSGD"])),
                           n_seeds=min(len(p["MIL"]), len(p["BSGD"]))))
    if not paired:
        return dict(script="analysis/posterior_gain.py", n_draws_per_group={}, n_seeds=None,
                    reduced_draw=None, cells=[], groups={}, pooled=None,
                    incomplete=incomplete, note="no paired P1 results yet")
    groups = sorted({r["group"] for r in paired})
    n_draws = {g: len({r["draw"] for r in paired if r["group"] == g}) for g in groups}
    n_seeds = min(r["n_seeds"] for r in paired)
    cells = []
    for (pp, b) in sorted({(r["period_px"], r["budget"]) for r in paired}, key=lambda t: t[1]):
        rows = [r for r in paired if r["period_px"] == pp and r["budget"] == b]
        cells.append(dict(period_px=pp, budget=b, K_rad_per_um=rows[0]["K_rad_per_um"],
                          **_dist([r["gain_dB"] for r in rows]),
                          by_group={g: _dist([r["gain_dB"] for r in rows if r["group"] == g])
                                    for g in groups if any(r["group"] == g for r in rows)}))
    return dict(script="analysis/posterior_gain.py",
                n_draws_per_group=n_draws, n_seeds=n_seeds,
                reduced_draw=bool(min(n_draws.values()) < P1_FULL_N_DRAWS
                                  or n_seeds < P1_FULL_N_SEEDS),
                cells=cells,
                groups={g: _dist([r["gain_dB"] for r in paired if r["group"] == g]) for g in groups},
                pooled=_dist([r["gain_dB"] for r in paired]),
                draws=paired, incomplete=incomplete,
                note="gain = seed-mean PSNR_si(MIL) - seed-mean PSNR_si(BSGD) on the same "
                     "posterior draw; interval = 2.5-97.5 percentiles over draws (and cells, "
                     "for pooled); positive favours MIL")


def main(argv=None):
    out = summarize(load_p1())
    if out["pooled"] is None:
        print("[posterior_gain] no paired P1 results yet; nothing written")
        for m in out["incomplete"]:
            print(f"  incomplete: {m}")
        return out
    p = out["pooled"]
    print(f"[posterior_gain] {p['n']} paired draws; MIL wins {100 * p['frac_draws_mil_wins']:.0f}%; "
          f"median {p['median_gain_dB']:+.2f} dB [{p['ci95_dB'][0]:+.2f}, {p['ci95_dB'][1]:+.2f}]"
          + ("  (reduced-draw estimate)" if out["reduced_draw"] else ""))
    for c in out["cells"]:
        print(f"  K={c['K_rad_per_um']:.2f} Bc={c['budget']:g}: median {c['median_gain_dB']:+.2f} dB, "
              f"MIL wins {100 * c['frac_draws_mil_wins']:.0f}% of {c['n']}")
    for m in out["incomplete"]:
        print(f"  incomplete: {m}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {paths.display(OUT)}")
    return out


if __name__ == "__main__":
    main()
