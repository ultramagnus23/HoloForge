r"""
check_claims.py -- does the data still back what the JOSA B manuscript says?

make_numbers_tex.py fills every number of the paper from the result files, so
a number can never be typed by hand. It cannot tell whether the SENTENCE
around the number is still true: "the model predicts ... with a median error
of \CrossKMedErr\%" reads fine with 12 and is false with 80. This script reads
the generated paper/numbers.tex and checks each claim the text makes against
the number that now fills it.

Every rule below was written on 16 Dec 2026, before any WP1-WP4 result
existed, so that the thresholds cannot be tuned to the outcome. Change one only
with a dated note in CHANGELOG.md saying why.

  PASS     the sentence is supported as written
  WARN     supported, but a reviewer will push on it; the note says what to do
  FAIL     the sentence is not supported; the note says which text to change
  PENDING  the number is not computed yet (its work package has not run)

Usage:  python scripts/check_claims.py [--strict]
Writes results/summary/claims_check.json and claims_check.md. Exit code 1 if
any claim FAILs (or, with --strict, WARNs), 0 otherwise. PENDING never fails:
the submission package already refuses to build while anything is pending.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
NUMBERS = os.path.join(paths.paper_root(), "numbers.tex")
FIG5 = os.path.join(ROOT, "figures", "paper", "Fig5_multidataset_validation.pdf")
OUT_DIR = paths.summary_dir()

# Macros that may stay pending at submission: no physical recording is
# reported (WP5), and the text says so in the abstract and in Section 5.
ALLOWED_PENDING = {"RecMILWins", "RecNPairs", "RecVerdict", "RecCrossKFracInside",
                   "RecCrossKMedErr", "RecCrossKVerdict", "RecLookupWinsKTwo",
                   "RecLookupVerdict"}

_MACRO = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$")


def read_macros(path: str = NUMBERS) -> dict[str, str | None]:
    """name -> value text, or None where the macro is [PENDING]."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = _MACRO.match(line.strip())
            if m:
                v = m.group(2)
                out[m.group(1)] = None if "PENDING" in v else v
    return out


def num(v):
    if v is None:
        return None
    try:
        return float(str(v).replace(",", "").replace("$", "").replace("\\,", "").strip())
    except ValueError:
        return None


class Checker:
    def __init__(self, macros: dict):
        self.m = macros
        self.rows: list[dict] = []

    def get(self, *names):
        return [num(self.m.get(n)) for n in names]

    def add(self, cid, where, claim, status, note, values=None):
        self.rows.append(dict(id=cid, where=where, claim=claim, status=status, note=note,
                              values=values or {}))

    def pending(self, cid, where, claim, names):
        miss = [n for n in names if self.m.get(n) is None]
        if miss:
            self.add(cid, where, claim, "PENDING", "waits on " + ", ".join(miss))
            return True
        return False


def run_checks(macros: dict, fig5_exists: bool | None = None) -> list[dict]:
    c = Checker(macros)

    # C1 coverage of the calibration (abstract, cover letter, Sec. 5.1)
    names = ["NMeasuredSeries", "NSpatialFreq", "NMedia", "NPapers"]
    claim = "calibrated on several measured series, media, spatial frequencies and papers"
    if not c.pending("C1", "abstract; cover letter", claim, names):
        ns, nk, nm, npap = c.get(*names)
        vals = dict(zip(names, (ns, nk, nm, npap)))
        if ns < 6 or nk < 3 or nm < 2:
            c.add("C1", "abstract; cover letter", claim, "FAIL",
                  "below the WP0 gate (6 series, 3 spatial frequencies, 2 media). Digitize "
                  "the remaining figures before submitting; the cover letter's answer to "
                  "the Applied Optics decision rests on this.", vals)
        elif npap < 2:
            c.add("C1", "Sec. 5 'What this establishes'", claim, "FAIL",
                  "all measured series come from one paper; 'several laboratories' is false.",
                  vals)
        elif npap < 3:
            c.add("C1", "Sec. 5 'What this establishes'", claim, "WARN",
                  "two papers only: 'several laboratories' should read 'two laboratories'.",
                  vals)
        else:
            c.add("C1", "abstract; cover letter", claim, "PASS", "", vals)

    # C2 the cross-K test is the mode the text describes (abstract, Sec. crossk)
    claim = "calibrated at one spatial frequency, the model predicts the others"
    mode = macros.get("CrossKMode")
    if mode is None:
        c.add("C2", "abstract; Sec. 5.2", claim, "PENDING", "waits on CrossKMode")
    elif "growth curves to saturated" in mode and "across" not in mode:
        c.add("C2", "abstract; Sec. 5.2", claim, "PASS", "", dict(CrossKMode=mode))
    else:
        c.add("C2", "abstract; Sec. 5.2", claim, "FAIL",
              "WP2 ran in the across-series fallback mode for at least one fit group. "
              "Reword the abstract sentence and the first two sentences of Sec. 5.2 "
              "(fallback wording is kept in changes_since_applied_optics.md).",
              dict(CrossKMode=mode))

    # C3 size of the cross-K error (abstract: 'predicts ... median error of X%')
    names = ["CrossKMedErr", "CrossKFracInside"]
    claim = "predicts the saturated index modulation at the other frequencies"
    if not c.pending("C3", "abstract; Sec. 5.2", claim, names):
        err, inside = c.get(*names)
        vals = dict(CrossKMedErr=err, CrossKFracInside=inside)
        if err > 30:
            c.add("C3", "abstract; Sec. 5.2", claim, "FAIL",
                  f"median error {err:.0f}% is too large for 'predicts'. Per WP2 this is a "
                  "result, not a reason to drop the section: say where it fails and why, "
                  "and change the abstract to 'misses by'.", vals)
        elif err > 15 or inside < 50:
            c.add("C3", "abstract; Sec. 5.2", claim, "WARN",
                  f"median error {err:.0f}%, {inside:.0f}% of held-out points inside the "
                  "95% band. Keep 'predicts' only with the error stated next to it (it is) "
                  "and name the frequencies where the band misses in Sec. 5.2.", vals)
        else:
            c.add("C3", "abstract; Sec. 5.2", claim, "PASS", "", vals)

    # C4 the headline: posterior gain (abstract, Sec. 5.4, conclusion, cover letter)
    names = ["PostFracWin", "PostMedianGain", "PostGainCILo", "PostGainCIHi"]
    claim = "over the calibrated posterior the designed exposure beats a media-blind optimizer"
    if not c.pending("C4", "abstract; Sec. 5.4; cover letter", claim, names):
        fw, med, lo, hi = c.get(*names)
        vals = dict(zip(names, (fw, med, lo, hi)))
        if med <= 0 or fw <= 50:
            c.add("C4", "abstract; Sec. 5.4; cover letter", claim, "FAIL",
                  "MIL does not win on most posterior draws. The headline claim is reversed: "
                  "title, abstract, conclusion and cover letter must be rewritten around "
                  "the nominal-grid result and its failure under calibration.", vals)
        elif lo <= 0:
            c.add("C4", "abstract; Sec. 5.4; cover letter", claim, "WARN",
                  "the 95% interval includes zero. 'beats ... in X% of draws' stays true; "
                  "do not add 'consistently' or 'robustly' anywhere.", vals)
        else:
            c.add("C4", "abstract; Sec. 5.4; cover letter", claim, "PASS", "", vals)
    kind = macros.get("PostEstimateKind")
    if kind and "reduced" in kind:
        c.add("C4b", "Sec. 5.4", "posterior estimate size", "WARN",
              "this is the pass-1 reduced-draw estimate (20 draws, 1 seed). The text says "
              "so; run pass 2 (50 draws, 3 seeds) if GPU time allows before submitting.",
              dict(PostEstimateKind=kind))

    # C5 gain at published transport values (Sec. 5.4)
    names = ["LOneNPositive", "LOneNCells"]
    claim = "MIL beats the media-blind design at published D0 and sigma"
    if not c.pending("C5", "Sec. 5.4", claim, names):
        pos, n = c.get(*names)
        vals = dict(LOneNPositive=pos, LOneNCells=n)
        if pos < n / 2:
            c.add("C5", "Sec. 5.4", claim, "FAIL",
                  "MIL loses in most cells at published transport values; the sentence must "
                  "say so and the abstract must not imply the gain transfers.", vals)
        elif pos < n:
            c.add("C5", "Sec. 5.4", claim, "WARN",
                  "MIL loses in at least one cell; name that cell in Sec. 5.4.", vals)
        else:
            c.add("C5", "Sec. 5.4", claim, "PASS", "", vals)

    # C6 fit quality behind 'calibrated' (Sec. 5.1)
    names = ["MultiNRMSEMedian", "MultiNRMSEMax"]
    claim = "the twin fits the measured series"
    if not c.pending("C6", "Sec. 5.1", claim, names):
        med, mx = c.get(*names)
        vals = dict(MultiNRMSEMedian=med, MultiNRMSEMax=mx)
        if med > 0.20:
            c.add("C6", "Sec. 5.1", claim, "FAIL",
                  "median NRMSE above 0.20: the twin does not describe the data well enough "
                  "to call it calibrated. Report it and drop 'calibrated' from the abstract.",
                  vals)
        elif med > 0.10 or mx > 0.30:
            c.add("C6", "Sec. 5.1", claim, "WARN",
                  "at least one series fits poorly (NRMSE > 0.30) or the median is above "
                  "0.10; name the worst series and its likely cause in Sec. 5.1.", vals)
        else:
            c.add("C6", "Sec. 5.1", claim, "PASS", "", vals)

    # C7 identifiability (Sec. 5.1 and Limitations)
    names = ["NConstrainedParams", "NUnconstrainedParams"]
    claim = "the data constrain the fitted parameters"
    if not c.pending("C7", "Sec. 5.1", claim, names):
        con, un = c.get(*names)
        vals = dict(NConstrainedParams=con, NUnconstrainedParams=un)
        c.add("C7", "Sec. 5.1", claim, "WARN" if un > 0 else "PASS",
              "some fitted parameters are not constrained; Sec. 5.1 states the count, and "
              "the posterior run inherits their spread (which is the honest choice)."
              if un > 0 else "", vals)

    # C8 the dn_max sweep covers the spread of the Bayfol fit groups (Sec. 5.1 -> 4.x)
    claim = "the fitted dn_max spread sets the range of the dn_max sweep (+-50%, a 3x span)"
    if not c.pending("C8", "Sec. 5.1; Sec. 4 robustness", claim, ["BayfolGroupDnMaxRatio"]):
        r, = c.get("BayfolGroupDnMaxRatio")
        vals = dict(BayfolGroupDnMaxRatio=r)
        if r > 3.0:
            c.add("C8", "Sec. 5.1; Sec. 4 robustness", claim, "FAIL",
                  f"the Bayfol groups differ by {r:.1f}x, more than the +-50% sweep spans. "
                  "Widen the sweep (analysis/sensitivity.py) or change the sentence.", vals)
        else:
            c.add("C8", "Sec. 5.1; Sec. 4 robustness", claim, "PASS", "", vals)

    # C9 reciprocity (Sec. 5.3): the text is written for either verdict
    claim = "gamma = 1 (dose reciprocity) used for all results"
    if not c.pending("C9", "Sec. 5.3", claim, ["GammaOneVerdict", "GammaFit"]):
        v = macros["GammaOneVerdict"]
        g, = c.get("GammaFit")
        if v == "outside":
            c.add("C9", "Sec. 5.3", claim, "WARN",
                  f"the data reject gamma = 1 (fit {g:.2f}). Every design result uses "
                  "gamma = 1; Sec. 5.3 states the cost, but add one sentence in Limitations "
                  "and, if GPU time allows, rerun P1 with the fitted gamma (WP3 note).",
                  dict(GammaOneVerdict=v, GammaFit=g))
        else:
            c.add("C9", "Sec. 5.3", claim, "PASS", "", dict(GammaOneVerdict=v, GammaFit=g))

    # C10 nothing but the recording macros is left pending
    left = sorted(n for n, v in macros.items() if v is None and n not in ALLOWED_PENDING)
    c.add("C10", "whole manuscript", "every number is computed", "PASS" if not left else
          "PENDING", "" if not left else "still pending: " + ", ".join(left))

    # C11 Fig. 5 is drawn from data
    if fig5_exists is None:
        fig5_exists = os.path.exists(FIG5)
    c.add("C11", "Fig. 5", "Fig. 5 drawn from the WP1-WP3 results",
          "PASS" if fig5_exists else "PENDING",
          "" if fig5_exists else "run figures/make_all.py after the fits")
    return c.rows


def to_markdown(rows) -> str:
    out = ["# Claims check", "",
           "Each row is a sentence of the manuscript and whether the current numbers "
           "back it. Generated by scripts/check_claims.py; do not edit.", "",
           "| | Status | Where | Claim | What to do |", "|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['id']} | {r['status']} | {r['where']} | {r['claim']} | "
                   f"{r['note'] or ''} |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="exit 1 on WARN as well")
    ap.add_argument("--numbers", default=NUMBERS)
    args = ap.parse_args(argv)
    if not os.path.exists(args.numbers):
        print(f"[check_claims] {args.numbers} missing: run scripts/make_numbers_tex.py first")
        return 1
    rows = run_checks(read_macros(args.numbers))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "claims_check.json"), "w") as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(OUT_DIR, "claims_check.md"), "w") as f:
        f.write(to_markdown(rows))
    width = max(len(r["claim"]) for r in rows)
    for r in rows:
        print(f"[{r['status']:7s}] {r['id']:4s} {r['claim']:{width}s}  {r['note']}")
    counts = {s: sum(r["status"] == s for r in rows) for s in ("PASS", "WARN", "FAIL", "PENDING")}
    print("[check_claims] " + ", ".join(f"{k} {v}" for k, v in counts.items())
          + " -> results/summary/claims_check.md")
    bad = counts["FAIL"] or (args.strict and counts["WARN"])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
