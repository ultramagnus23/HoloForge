"""
Where the Part 2 pipeline reads and writes. Every location is decided here.

  results_root()  HOLOFORGE_RESULTS_ROOT, else part2/code/results
  logs_root()     HOLOFORGE_LOGS_ROOT,    else part2/code/logs
  data_root()     part2/code/data   (always in the repository)
  paper_root()    part2/paper       (always in the repository)
  summary_dir()   results_root()/summary

The two variables let a fresh clone keep its results somewhere that outlives
the session (Google Drive, /kaggle/working). With both unset, every path is
the one the repository has always used.

result_json(name) covers the results_*.json files (fits, RCWA, gradient check)
that are committed directly in part2/code rather than in results/. They stay
there by default and move into results_root() when that is outside the default
folder, so a fit made in a cloud session is kept with the runs that depend on it.

runner/holorun.py is stdlib-only and builds into an .exe, so it repeats the
two environment lookups instead of importing this module;
tests/test_paths_and_platform.py checks that the two agree.
"""
from __future__ import annotations

import os

CODE = os.path.dirname(os.path.abspath(__file__))


def _from_env(var: str, default: str) -> str:
    value = os.environ.get(var)
    return os.path.abspath(os.path.expanduser(value)) if value else default


_DEFAULT_RESULTS = os.path.join(CODE, "results")


def results_root() -> str:
    return _from_env("HOLOFORGE_RESULTS_ROOT", _DEFAULT_RESULTS)


def logs_root() -> str:
    return _from_env("HOLOFORGE_LOGS_ROOT", os.path.join(CODE, "logs"))


def data_root() -> str:
    return os.path.join(CODE, "data")


def paper_root() -> str:
    return os.path.normpath(os.path.join(CODE, "..", "paper"))


def summary_dir() -> str:
    return os.path.join(results_root(), "summary")


def result_json(name: str) -> str:
    """Path of a results_*.json file (or results_r1_* folder); see above."""
    root = results_root()
    # Compare paths, not "is the variable set": the runner always passes it on.
    in_repo = os.path.normcase(root) == os.path.normcase(_DEFAULT_RESULTS)
    return os.path.join(CODE if in_repo else root, name)


def display(path: str) -> str:
    """`path` relative to part2/code for messages, or unchanged when it is on
    another drive (os.path.relpath raises there on Windows)."""
    try:
        return os.path.relpath(path, CODE)
    except ValueError:
        return path
