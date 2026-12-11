"""Where the media-in-the-loop gain disappears, from the committed per-job results.

Three ways to lose it, each as the paired PSNR gain of MIL over BSGD:
  1. spatial frequency x contrast budget (tier M1)
  2. fringe slant (tier S8)
  3. one twin parameter wrong at record time (tier S3, K-averaged)

Writes results/summary/GAIN_LIMITS.md, results/summary/gain_limits.json and
figures/paper/gain_limits.pdf (+ .png). Run from part2/code:
    python analysis/gain_limits.py
"""
from __future__ import annotations

import json
import os
import sys

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for sub in ("", "experiments", "figures"):
    sys.path.insert(0, os.path.join(CODE, sub))

import numpy as np

import make_all as fa
from analysis.aggregate import BUDGETS, gain_curve, mean_std_median_ci95, paired_gain
from style import COLORS, new_fig, panel_label, savefig

# A reading aid, not a statistical test: gains under this are called marginal.
MARGINAL_DB = 0.5


def verdict(mean: float, lo: float, hi: float) -> str:
    if hi <= 0:
        return "lost"          # the whole 95% interval is at or below zero
    if lo <= 0:
        return "unresolved"    # interval includes zero
    return "marginal" if mean < MARGINAL_DB else "holds"


def frequency_cells(grouped) -> list[dict]:
    return [dict(budget=b, K=K, gain=m, lo=lo, hi=hi, verdict=verdict(m, lo, hi))
            for b in BUDGETS for K, m, lo, hi in gain_curve(grouped, "M1", b)]


def slant_cells(results) -> list[dict]:
    by: dict = {}
    for r in results:
        if r["experiment_id"] != "S8":
            continue
        c = r["config"]
        key = (round(c["K_nominal"], 4), float(c["slant_deg"]))
        by.setdefault(key, {}).setdefault(r["method_id"], []).append(r)
    out = []
    for (K, slant), arms in sorted(by.items()):
        gains = [g for _, g in paired_gain(arms.get("MIL", []), arms.get("BSGD", []), key="psnr")]
        if gains:
            s = mean_std_median_ci95(gains)
            out.append(dict(K=K, slant_deg=slant, gain=s["mean"], lo=s["ci95_lo"], hi=s["ci95_hi"],
                            verdict=verdict(s["mean"], s["ci95_lo"], s["ci95_hi"])))
    return out


def mismatch_cells(results) -> list[dict]:
    curves = fa._s3_param_curves([r for r in results if r["experiment_id"] == "S3"])
    return [dict(param=p, error_pct=pct, gain=m, lo=lo, hi=hi, verdict=verdict(m, lo, hi))
            for p, pts in curves.items() for pct, m, lo, hi in pts]


def table(rows: list[dict], cols: list[tuple[str, str, str]]) -> str:
    head = "| " + " | ".join(h for _, h, _ in cols) + " | gain (dB) | 95% CI | verdict |"
    lines = [head, "|" + "---|" * (len(cols) + 3)]
    for r in rows:
        cells = [format(r[k], f) for k, _, f in cols]
        lines.append("| " + " | ".join(cells)
                     + f" | {r['gain']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['verdict']} |")
    return "\n".join(lines)


def figure(freq, slant, mismatch, path) -> None:
    fig, (a, b, c) = new_fig(width="text", height_in=2.4, ncols=3)
    colors = [COLORS["blue"], COLORS["vermillion"], COLORS["bluish_green"], COLORS["reddish_purple"]]
    markers = ["o", "s", "^", "D"]

    def series(ax, rows, group, x, label):
        for i, g in enumerate(sorted({r[group] for r in rows})):
            s = sorted((r for r in rows if r[group] == g), key=lambda r: r[x])
            ax.errorbar([r[x] for r in s], [r["gain"] for r in s],
                        yerr=[[r["gain"] - r["lo"] for r in s], [r["hi"] - r["gain"] for r in s]],
                        color=colors[i % 4], marker=markers[i % 4], ms=3, capsize=1.5, label=label(g))
        ax.axhline(0, color=COLORS["black"], lw=0.6)
        ax.axhspan(-10, MARGINAL_DB, color=COLORS["black"], alpha=0.07, lw=0)
        ys = [r["lo"] for r in rows] + [r["hi"] for r in rows]
        ax.set_ylim(min(ys) - 0.15, max(ys) + 0.15)
        ax.legend(frameon=False, fontsize=5.5)

    series(a, freq, "budget", "K", lambda g: rf"$B_c={g:.0f}$")
    a.set_xscale("log")
    a.set_xticks(fa.K_TICKS, [str(k) for k in fa.K_TICKS])
    a.minorticks_off()
    a.set_xlabel(r"$K$ (rad/$\mu$m)")
    a.set_ylabel("MIL $-$ BSGD (dB)")
    series(b, slant, "K", "slant_deg", lambda g: rf"$K={g:.2f}$")
    b.set_xlabel("fringe slant (deg)")
    series(c, mismatch, "param", "error_pct", lambda g: fa.S3_PARAM_LABELS.get(g, g))
    c.set_xlabel("twin parameter error (%)")
    for ax, letter in zip((a, b, c), "abc"):
        panel_label(ax, letter)
    savefig(fig, path)
    fig.savefig(path.replace(".pdf", ".png"), dpi=220)


def main(argv=None) -> int:
    results = fa.load_all_results()
    grouped = fa.load_grouped_complete()
    freq, slant, mism = frequency_cells(grouped), slant_cells(results), mismatch_cells(results)
    if not (freq and slant and mism):
        print("gain_limits: missing M1, S8 or S3 results", file=sys.stderr)
        return 1
    out = os.path.join(CODE, "results", "summary")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "gain_limits.json"), "w", newline="\n") as f:
        json.dump(dict(marginal_db=MARGINAL_DB, frequency=freq, slant=slant, mismatch=mism), f, indent=1)
    not_holding = lambda rows: [r for r in rows if r["verdict"] != "holds"]
    md = [
        "# Where the media-in-the-loop gain disappears",
        "",
        "Generated by `analysis/gain_limits.py`; do not edit by hand. Simulation only.",
        "",
        "Gain is MIL minus BSGD, paired by seed. **lost**: the 95% interval is at or below zero. "
        "**unresolved**: it includes zero. **marginal**: above zero but under "
        f"{MARGINAL_DB} dB (a reading threshold, not a test). **holds**: the rest.",
        "",
        f"## Spatial frequency and contrast budget: {len(not_holding(freq))} of {len(freq)} cells do not hold",
        "",
        table(not_holding(freq), [("budget", "B_c", ".0f"), ("K", "K (rad/um)", ".2f")]),
        "",
        "## Fringe slant (all cells)",
        "",
        table(slant, [("K", "K (rad/um)", ".2f"), ("slant_deg", "slant (deg)", "g")]),
        "",
        f"## Twin miscalibration: {len(not_holding(mism))} of {len(mism)} points do not hold",
        "",
        table(not_holding(mism), [("param", "parameter", "s"), ("error_pct", "error (%)", "+g")])
        if not_holding(mism) else "Every point holds.",
        "",
    ]
    with open(os.path.join(out, "GAIN_LIMITS.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md))
    figure(freq, slant, mism, os.path.join(CODE, "figures", "paper", "gain_limits.pdf"))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
