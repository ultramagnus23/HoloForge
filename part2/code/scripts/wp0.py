"""
WP0 helper: validate digitized data the moment it is saved, then fit it.

    python scripts/wp0.py              watch data/literature/inbox/ (Ctrl+C to stop)
    python scripts/wp0.py check        one pass: ingest, validate, gate status
    python scripts/wp0.py run          WP1-3 preview on what is ready (quick bootstrap)
    python scripts/wp0.py run --final  WP1-3 at full size, canonical result files

Workflow (details per figure in data/literature/WP0_CHECKLIST.md):
  1. In WebPlotDigitizer, export ONE dataset as CSV and save it to
     data/literature/inbox/<name>.csv, where <name> is one of the template
     names in data/literature/templates/ (`check` lists them). Transcribed table
     rows go in the same way: a file of "x,y" lines.
  2. The watcher picks it up within ~2 s and
       * moves an old AI-read CSV of the same name to superseded/ (git mv),
       * writes data/literature/<name>.csv in the repository schema
         (x,y,source_doi,figure_id,digitized_by,date), sorted by x,
       * copies the template to data/literature/<name>.yaml if there is no
         YAML yet (an existing one is never overwritten: your edits stay),
       * validates the pair and prints exactly what is wrong, including
         unresolved TODO fields, points outside the figure's axis range,
         and a y scale that looks like a missing y_multiplier.
  3. Fix TODOs in data/literature/<name>.yaml; saving it re-validates.
  4. Whenever the set of valid series changes, a WP1-3 preview (50 bootstrap
     resamples) starts in the background, writing to results/wp0_preview/,
     never to the canonical results_*.json. A newer save restarts it.

Never type points by eye into the inbox: only WPD exports and transcribed
table values (ground rule 2). The tool cannot tell the difference; you can.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(CODE, "experiments"))

import numpy as np
import yaml

import fit_multidataset as fm
import paths

LIT = fm.LITERATURE_DIR
INBOX = os.path.join(LIT, "inbox")
TEMPLATES = os.path.join(LIT, "templates")
SUPERSEDED = os.path.join(LIT, "superseded")
PREVIEW = os.path.join(paths.results_root(), "wp0_preview")
LEGACY = {"bruder2017_growth_dn_K8.98_exp", "bruder2017_growth_dn_K8.98_sim",
          "hsieh2022_growth_dn_K24.94"}
DEFAULT_BY = {"table_transcription": "transcribed by hand from the published table",
              None: "WebPlotDigitizer"}
SCHEMA = ["x", "y", "source_doi", "figure_id", "digitized_by", "date"]


def say(msg=""):
    print(msg, flush=True)


def templates() -> dict[str, dict]:
    out = {}
    for fn in sorted(os.listdir(TEMPLATES)):
        if fn.endswith(".yaml"):
            with open(os.path.join(TEMPLATES, fn)) as f:
                out[fn[:-5]] = yaml.safe_load(f)
    return out


# ------------------------------------------------------------------ parsing

def parse_points(path: str) -> list[tuple[float, float]]:
    """x,y pairs from a WPD export or a typed table file.

    Accepts comma, semicolon or tab separators, an optional header, and the
    repository schema itself (only x and y are read).
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        text = f.read()
    if not text.strip():
        raise ValueError("file is empty")
    delim = max([",", ";", "\t"], key=text.count)
    rows = [r for r in csv.reader(io.StringIO(text), delimiter=delim) if any(c.strip() for c in r)]
    pts = []
    for i, r in enumerate(rows):
        try:
            pts.append((float(r[0]), float(r[1])))
        except (ValueError, IndexError):
            if i == 0:
                continue                      # header
            raise ValueError(f"line {i + 1} is not two numbers: {r}")
    if len(pts) < 3:
        raise ValueError(f"only {len(pts)} points (need at least 3)")
    return sorted(pts)


# ------------------------------------------------------------------ ingest

def ingest(name: str, tmpl: dict, by: str | None) -> list[str]:
    """Inbox file -> repository CSV (+ YAML from template). Returns notes."""
    notes = []
    src = os.path.join(INBOX, name + ".csv")
    pts = parse_points(src)
    dst_csv = os.path.join(LIT, name + ".csv")
    dst_yaml = os.path.join(LIT, name + ".yaml")
    if name in LEGACY and os.path.exists(dst_csv) and not os.path.exists(dst_yaml):
        os.makedirs(SUPERSEDED, exist_ok=True)
        target = os.path.join(SUPERSEDED, name + ".csv")
        if not os.path.exists(target):
            r = subprocess.run(["git", "mv", dst_csv, target], cwd=CODE,
                               capture_output=True, text=True)
            if r.returncode:
                shutil.move(dst_csv, target)
            notes.append(f"moved the old AI-read {name}.csv to superseded/")
    date = dt.date.fromtimestamp(os.path.getmtime(src)).isoformat()
    if not os.path.exists(dst_yaml):
        meta = {k: v for k, v in tmpl.items()}
        meta["digitized_by"] = by or DEFAULT_BY.get(meta.get("data_kind"), DEFAULT_BY[None])
        meta["digitized_date"] = date
        with open(dst_yaml, "w") as f:
            f.write(f"# Created from templates/{name}.yaml by scripts/wp0.py. Edit freely;\n"
                    "# the tool never overwrites this file.\n")
            yaml.safe_dump(meta, f, sort_keys=False, width=100)
        notes.append(f"created {name}.yaml from the template")
    with open(dst_yaml) as f:
        meta = yaml.safe_load(f)
    with open(dst_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SCHEMA)
        for x, y in pts:
            w.writerow([repr(x), repr(y), meta.get("source_doi"), meta.get("figure"),
                        meta.get("digitized_by"), meta.get("digitized_date")])
    notes.append(f"wrote {name}.csv ({len(pts)} points)")
    return notes


# ------------------------------------------------------------------ validation

def extra_checks(name: str, meta: dict, x: np.ndarray, y: np.ndarray) -> list[str]:
    """Checks beyond the fitter's own: plausibility of what was digitized."""
    probs = []
    if len(np.unique(x)) < len(x):
        probs.append("repeated x values (a point clicked twice?)")
    ym = meta.get("y_multiplier", 1.0)
    try:
        yv = y * float(ym)
    except (TypeError, ValueError):
        return probs
    xr, yr = meta.get("expected_x_range"), meta.get("expected_y_range")
    if xr and (x.min() < xr[0] or x.max() > xr[1]):
        probs.append(f"x spans {x.min():.4g}..{x.max():.4g}, outside the figure's range {xr} "
                     "(axis calibration, or wrong units?)")
    if yr and (yv.min() < yr[0] - 1e-12 or yv.max() > yr[1]):
        hint = " (missing y_multiplier, e.g. 1.0e-3?)" if yv.max() > yr[1] else ""
        probs.append(f"y x multiplier spans {yv.min():.4g}..{yv.max():.4g}, outside {yr}{hint}")
    if meta.get("x_quantity") == "spatial_frequency" and x.max() < 50:
        probs.append("spatial frequency x looks like lines/um or rad/um; it must be lines/mm")
    return probs


def read_pair(name):
    with open(os.path.join(LIT, name + ".yaml")) as f:
        meta = yaml.safe_load(f) or {}
    with open(os.path.join(LIT, name + ".csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    return meta, np.array([float(r["x"]) for r in rows]), np.array([float(r["y"]) for r in rows])


def duplicate_agreement(name, meta, x, y) -> str | None:
    """For a Fig. 5 series: median relative difference from its table twin."""
    other = meta.get("duplicate_of")
    if not other or not os.path.exists(os.path.join(LIT, other + ".csv")):
        return None
    m2, x2, y2 = read_pair(other)
    try:
        a = y * float(meta.get("y_multiplier", 1.0))
        b = y2 * float(m2.get("y_multiplier", 1.0))
    except (TypeError, ValueError):
        return None
    common = [(xi, ai) for xi, ai in zip(x, a) if np.min(np.abs(x2 - xi)) <= 0.03 * xi]
    if not common:
        return f"no x in common with {other}"
    rel = [abs(ai - b[np.argmin(np.abs(x2 - xi))]) / abs(b[np.argmin(np.abs(x2 - xi))])
           for xi, ai in common]
    return (f"digitizing check against {other}: median |diff| {100 * np.median(rel):.1f}%, "
            f"max {100 * np.max(rel):.1f}% over {len(common)} matched points")


def status(verbose=True) -> dict:
    tm = templates()
    series, excluded = fm.load_series()
    ok = {s.name: s for s in series}
    bad = {e.name: e.reason for e in excluded}
    rows = []
    for name, tmpl in tm.items():
        have_csv = os.path.exists(os.path.join(LIT, name + ".csv"))
        have_yaml = os.path.exists(os.path.join(LIT, name + ".yaml"))
        if not have_yaml:
            state = "todo" if not have_csv or name in LEGACY else "no yaml"
            if name in LEGACY and have_csv:
                state = "todo (old AI read still in place)"
            rows.append((name, state, []))
            continue
        meta, x, y = read_pair(name)
        probs = extra_checks(name, meta, x, y)
        if name in bad and not bad[name].startswith("duplicate of"):
            probs.insert(0, bad[name])
        info = duplicate_agreement(name, meta, x, y)
        if probs:
            state = "INVALID"
        elif name in ok:
            state = "ok" if ok[name].is_measurement else "ok (model output: comparison only)"
        else:
            state = "ok (cross-check only)"
        rows.append((name, state, probs + ([info] if info else [])))
    meas = [s for s in series if s.is_measurement and not any(
        p for n, st, p in rows if n == s.name and st == "INVALID")]
    Ks = set()
    for s in meas:
        Ks.update([round(s.K, 2)] if s.K is not None
                  else [round(2 * np.pi * xi / 1000, 2) for xi in s.x])
    media = {s.medium_config for s in meas}
    gate = dict(series=len(meas), K=len(Ks), media=len(media))
    passed = gate["series"] >= 6 and gate["K"] >= 3 and gate["media"] >= 2
    if verbose:
        say(f"\n--- WP0 status {dt.datetime.now():%H:%M:%S} ---")
        for name, state, notes in rows:
            say(f"  [{state}] {name}")
            for n in notes:
                say(f"      - {n}")
        say(f"  gate: {gate['series']}/6 measured series, {gate['K']}/3 spatial "
            f"frequencies, {gate['media']}/2 media -> {'PASSED' if passed else 'not yet'}"
            "  (plus: pytest tests/test_fit_literature_curves.py)")
    return dict(rows=rows, gate=gate, passed=passed,
                ready=sorted(s.name for s in meas))


# ------------------------------------------------------------------ fitting

def fit_commands(final: bool) -> list[list[str]]:
    py = sys.executable
    if final:
        return [[py, "experiments/fit_multidataset.py"],
                [py, "experiments/predict_cross_k.py"],
                [py, "experiments/fit_reciprocity.py"]]
    os.makedirs(PREVIEW, exist_ok=True)
    q = ["--n-boot", "50", "--n-starts", "3"]
    return [[py, "experiments/fit_multidataset.py", *q, "--out",
             os.path.join(PREVIEW, "results_multidataset_fit.json")],
            [py, "experiments/predict_cross_k.py", *q, "--out",
             os.path.join(PREVIEW, "results_cross_k_prediction.json")],
            [py, "experiments/fit_reciprocity.py", *q, "--out",
             os.path.join(PREVIEW, "results_reciprocity.json")]]


class Runner:
    """WP1-3 preview chain in the background; restarted when the data changes."""

    def __init__(self):
        self.proc, self.queue, self.log = None, [], None

    def start(self):
        self.stop()
        os.makedirs(PREVIEW, exist_ok=True)
        self.queue = fit_commands(final=False)
        self.log = open(os.path.join(PREVIEW, "preview.log"), "w")
        say(f"  WP1-3 preview started; log: {paths.display(self.log.name)}")
        self._next()

    def _next(self):
        if not self.queue:
            say("  WP1-3 preview finished; results in results/wp0_preview/")
            self.proc = None
            return
        cmd = self.queue.pop(0)
        self.log.write(f"\n$ {' '.join(cmd[1:])}\n")
        self.log.flush()
        env = dict(os.environ, PYTHONUTF8="1")
        self.proc = subprocess.Popen(cmd, cwd=CODE, stdout=self.log, stderr=subprocess.STDOUT, env=env)

    def poll(self):
        if self.proc and self.proc.poll() is not None:
            if self.proc.returncode:
                say(f"  preview step failed (exit {self.proc.returncode}); see preview.log")
                self.queue = []
            self._next()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            say("  (previous preview stopped: data changed)")
        self.proc, self.queue = None, []


# ------------------------------------------------------------------ commands

def scan_inbox(tm, seen, by) -> bool:
    changed = False
    os.makedirs(INBOX, exist_ok=True)
    for fn in sorted(os.listdir(INBOX)):
        if not fn.lower().endswith(".csv"):
            continue
        path = os.path.join(INBOX, fn)
        st = os.stat(path)
        key = (st.st_mtime, st.st_size)
        if seen.get(path) == key:
            continue
        if time.time() - st.st_mtime < 1.0:
            continue                                  # still being written
        seen[path] = key
        name = fn[:-4]
        say(f"\n>> {fn}")
        if name not in tm:
            close = [n for n in tm if n.split("_")[0] == name.split("_")[0]]
            say(f"  ! not a known dataset name. Rename to one of: {', '.join(close or tm)}")
            continue
        try:
            for n in ingest(name, tm[name], by):
                say(f"  {n}")
            changed = True
        except Exception as e:
            say(f"  ! could not read it: {e}")
    for fn in sorted(os.listdir(LIT)):
        if fn.endswith(".yaml") and fn[:-5] in tm:
            path = os.path.join(LIT, fn)
            key = (os.stat(path).st_mtime,)
            if seen.get(path) != key:
                if path in seen:
                    say(f"\n>> {fn} edited")
                    changed = True
                seen[path] = key
    return changed


def cmd_check(args):
    tm = templates()
    scan_inbox(tm, {}, args.by)
    st = status()
    if getattr(args, "require_gate", False) and not st["passed"]:
        return 2
    return 0


def cmd_run(args):
    st = status()
    if not st["ready"]:
        say("nothing valid to fit yet")
        return 1
    for cmd in fit_commands(args.final):
        say(f"$ {' '.join(cmd[1:])}")
        rc = subprocess.call(cmd, cwd=CODE, env=dict(os.environ, PYTHONUTF8="1"))
        if rc:
            return rc
    return 0


def cmd_watch(args):
    tm = templates()
    seen = {}
    runner = Runner()
    say(f"watching {os.path.relpath(INBOX, CODE)} and the YAMLs in "
        f"{os.path.relpath(LIT, CODE)} (Ctrl+C to stop)")
    scan_inbox(tm, seen, args.by)
    last_ready = None
    st = status()
    try:
        while True:
            if scan_inbox(tm, seen, args.by):
                st = status()
            if st["ready"] != last_ready:
                last_ready = st["ready"]
                if last_ready and not args.no_fit:
                    runner.start()
            runner.poll()
            time.sleep(2.0)
    except KeyboardInterrupt:
        runner.stop()
        say("stopped")


def main(argv=None):
    ap = argparse.ArgumentParser(description="WP0 digitizing helper")
    ap.add_argument("command", nargs="?", default="watch", choices=["watch", "check", "run"])
    ap.add_argument("--final", action="store_true", help="run: full-size WP1-3, canonical outputs")
    ap.add_argument("--no-fit", action="store_true", help="watch: validate only")
    ap.add_argument("--require-gate", action="store_true",
                    help="check: exit 2 unless the WP0 gate is met")
    ap.add_argument("--by", default=None,
                    help="digitized_by for new YAMLs (default 'WebPlotDigitizer', or "
                         "'transcribed by hand...' for tables)")
    args = ap.parse_args(argv)
    return {"watch": cmd_watch, "check": cmd_check, "run": cmd_run}[args.command](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
