"""One command for every figure in the paper and supplement:  python reproduce_figures.py

Rebuilds each figure from the committed per-job results (no simulation is rerun),
then reads manuscript.tex and supplement.tex and fails unless every
\\includegraphics file they name was written by this run from real data.
Also writes the gain-limits tables and figure (analysis/gain_limits.py).
Takes about a minute on a CPU. LaTeX is not needed.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(CODE, "..", "paper")


def run(script: str) -> int:
    print(f"== {script}", flush=True)
    env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg")
    return subprocess.call([sys.executable, os.path.join(CODE, script)], cwd=CODE, env=env)


def figures_named_in_paper() -> list[str]:
    names = []
    for tex in ("manuscript.tex", "supplement.tex"):
        with open(os.path.join(PAPER, tex), encoding="utf-8") as f:
            body = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in f)
        names += re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)
    return sorted({os.path.normpath(os.path.join(PAPER, n)) for n in names})


def main() -> int:
    start = time.time() - 1.0
    # make_all returns non-zero if any figure fell back to a placeholder.
    for script in ("figures/make_all.py", "analysis/gain_limits.py"):
        if run(script):
            print(f"FAILED: {script}", file=sys.stderr)
            return 1
    wanted = figures_named_in_paper()
    stale = [p for p in wanted if not os.path.exists(p) or os.path.getmtime(p) < start]
    if stale or not wanted:
        print("FAILED: figures the paper includes but this run did not write:", file=sys.stderr)
        for p in stale:
            print("  " + p, file=sys.stderr)
        return 1
    print(f"OK: all {len(wanted)} figures included by the paper were rebuilt from committed results.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
