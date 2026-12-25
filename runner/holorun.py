#!/usr/bin/env python3
"""HoloForge portable runner.

One entry point for running the Part 2 simulations on any machine (your laptop,
the Ashoka makerspace GPUs, a lab box) without touching the system Python.

Stdlib only, so it builds into a small single-file .exe with PyInstaller and
also runs as a plain script:  python runner/holorun.py <command>

Commands
  setup      create a self-contained environment in <repo>/.holoenv with the
             PyTorch build that matches this machine's GPU driver
  doctor     report GPUs, check torch sees them, run the fast test suite
  probe      time one job per method on this GPU and estimate campaign hours
  campaign   run a manifest queue across all GPUs (resumable; Ctrl+C is safe)
  fits       run the literature twin fits (CPU)
  rebuild    regenerate numbers.tex and every figure from committed results
  paper      the whole JOSA B pipeline in one go, once the digitized CSVs are
             in: data check, fits, L1 and P1 runs, summaries, numbers, claims
             check, figures, PDFs (resumable: rerun after any interruption)
  pack       zip results + logs into <repo>/out/ to carry back on a drive
  (none)     interactive menu, for double-clicking the .exe

Everything the runner creates lives inside the repository folder, so the whole
folder can be copied to an external drive and moved between machines. The
environment itself is machine-specific (it holds a CUDA build of torch): run
`setup` once on each new machine; it takes a few minutes and is skipped when
the existing environment already works there.

On Kaggle and Colab, which ship PyTorch, there is no environment to build: the
runner uses the Python it was started with. --use-current-python (or
HOLOFORGE_USE_CURRENT_PYTHON=1) asks for the same on any other machine.

HOLOFORGE_RESULTS_ROOT and HOLOFORGE_LOGS_ROOT move results and logs out of the
repository, for example to Google Drive. The committed results are copied there
first (existing files are never overwritten), because the paper's numbers are
computed from all tiers together.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

PY_VERSION = "3.11"
IS_WIN = os.name == "nt"
DEFAULT_GPU_QUEUE = "NZ0,M1A,S8,M2,S4,S5,S1,M1B"
DEFAULT_CPU_QUEUE = "S1X,M1C,M2R,S2R"


# --------------------------------------------------------------------------- paths
def _start_dir() -> Path:
    if getattr(sys, "frozen", False):          # PyInstaller exe
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def find_root() -> Path:
    """The repository root is the first ancestor that contains part2/code."""
    env = os.environ.get("HOLOFORGE_ROOT")
    if env:
        return Path(env).resolve()
    d = _start_dir()
    for cand in [d, *d.parents]:
        if (cand / "part2" / "code" / "holomedia").is_dir():
            return cand
    sys.exit("holorun: cannot find the HoloForge folder (looked for part2/code "
             "above %s). Put the runner inside the repository folder or set "
             "HOLOFORGE_ROOT." % d)


ROOT = find_root()
CODE = ROOT / "part2" / "code"
ENV = ROOT / ".holoenv"
OUT = ROOT / "out"
BIN = ROOT / "runner" / "bin"
WHEELS = ROOT / "runner" / "wheels"


def results_root() -> Path:
    """Same rule as part2/code/paths.py (not imported: the .exe is stdlib-only)."""
    env = os.environ.get("HOLOFORGE_RESULTS_ROOT")
    return Path(os.path.abspath(os.path.expanduser(env))) if env else CODE / "results"


def logs_root() -> Path:
    env = os.environ.get("HOLOFORGE_LOGS_ROOT")
    return Path(os.path.abspath(os.path.expanduser(env))) if env else CODE / "logs"


def detect_platform() -> str:
    """'kaggle', 'colab' or 'local'."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    try:
        found = importlib.util.find_spec("google.colab") is not None
    except (ImportError, ValueError):          # no `google` package at all
        found = False
    return "colab" if found else "local"


_CURRENT_PYTHON_FLAG = False                   # set by --use-current-python


def use_current_python() -> bool:
    return (_CURRENT_PYTHON_FLAG or os.environ.get("HOLOFORGE_USE_CURRENT_PYTHON") == "1"
            or detect_platform() != "local")


def env_python() -> Path:
    return ENV / ("Scripts/python.exe" if IS_WIN else "bin/python")


def say(msg: str) -> None:
    print(f"[holorun] {msg}", flush=True)


def run(cmd, **kw) -> int:
    say("$ " + " ".join(str(c) for c in cmd))
    return subprocess.call([str(c) for c in cmd], **kw)


def child_env(extra: dict | None = None) -> dict:
    e = dict(os.environ)
    e["PYTHONUTF8"] = "1"
    e["PYTHONUNBUFFERED"] = "1"
    if not use_current_python():               # these belong to the other Python
        e.pop("PYTHONHOME", None)
        e.pop("PYTHONPATH", None)
    e["HOLOFORGE_RESULTS_ROOT"] = str(results_root())
    e["HOLOFORGE_LOGS_ROOT"] = str(logs_root())
    if extra:
        e.update(extra)
    return e


# --------------------------------------------------------------------------- GPU
def detect_gpus() -> dict:
    """GPU names, memory and the driver's max CUDA version, from nvidia-smi."""
    info = {"driver_cuda": None, "gpus": []}
    smi = shutil.which("nvidia-smi")
    if not smi and IS_WIN:
        p = Path(r"C:\Windows\System32\nvidia-smi.exe")
        smi = str(p) if p.exists() else None
    if not smi:
        return info
    try:
        head = subprocess.run([smi], capture_output=True, text=True, timeout=20).stdout
        m = re.search(r"CUDA Version:\s*([0-9]+)\.([0-9]+)", head)
        if m:
            info["driver_cuda"] = (int(m.group(1)), int(m.group(2)))
        q = subprocess.run([smi, "--query-gpu=index,name,memory.total",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout
        for line in q.strip().splitlines():
            idx, name, mem = [s.strip() for s in line.split(",")]
            info["gpus"].append({"index": int(idx), "name": name, "mem_mb": int(float(mem))})
    except Exception as exc:  # nvidia-smi present but broken: treat as no GPU
        say(f"nvidia-smi failed ({exc}); treating this machine as CPU-only")
    return info


def torch_indexes(info: dict) -> list[tuple[str, str]]:
    """PyTorch wheel indexes to try, newest CUDA build first. A driver runs any
    CUDA build up to its own version, and not every torch release is published
    for every build, so setup walks this list until an install succeeds."""
    cpu = [("cpu", "https://download.pytorch.org/whl/cpu")]
    cu = info["driver_cuda"]
    if platform.system() == "Darwin":
        return [("default", "")]
    if not cu or not info["gpus"]:
        return cpu
    v = cu[0] * 10 + cu[1]
    tags = [(132, "cu132"), (130, "cu130"), (129, "cu129"), (128, "cu128"),
            (126, "cu126"), (124, "cu124"), (121, "cu121"), (118, "cu118")]
    return [(t, f"https://download.pytorch.org/whl/{t}") for need, t in tags if v >= need] or cpu


# --------------------------------------------------------------------------- uv
def find_uv() -> str:
    exe = "uv.exe" if IS_WIN else "uv"
    local = BIN / exe
    if local.exists():
        return str(local)
    on_path = shutil.which("uv")
    if on_path:
        return on_path
    return download_uv()


def download_uv() -> str:
    """Fetch the standalone uv binary into runner/bin (one-time, needs internet).
    uv also downloads Python itself, so the machine needs no Python install."""
    arch = platform.machine().lower()
    arch = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "aarch64",
            "aarch64": "aarch64"}.get(arch, arch)
    if IS_WIN:
        asset = f"uv-{arch}-pc-windows-msvc.zip"
    elif platform.system() == "Darwin":
        asset = f"uv-{arch}-apple-darwin.tar.gz"
    else:
        asset = f"uv-{arch}-unknown-linux-gnu.tar.gz"
    url = f"https://github.com/astral-sh/uv/releases/latest/download/{asset}"
    BIN.mkdir(parents=True, exist_ok=True)
    tmp = BIN / asset
    say(f"downloading uv ({asset}) ...")
    urllib.request.urlretrieve(url, tmp)
    if asset.endswith(".zip"):
        with zipfile.ZipFile(tmp) as z:
            for n in z.namelist():
                if n.endswith("uv.exe"):
                    (BIN / "uv.exe").write_bytes(z.read(n))
    else:
        import tarfile
        with tarfile.open(tmp) as t:
            for m in t.getmembers():
                if m.name.endswith("/uv") or m.name == "uv":
                    f = t.extractfile(m)
                    (BIN / "uv").write_bytes(f.read())
        (BIN / "uv").chmod(0o755)
    tmp.unlink(missing_ok=True)
    return str(BIN / ("uv.exe" if IS_WIN else "uv"))


# --------------------------------------------------------------------------- commands
def env_works(want_cuda: bool) -> bool:
    py = env_python()
    if not py.exists():
        return False
    code = ("import torch,numpy,scipy,yaml,sys;"
            "sys.exit(0 if (torch.cuda.is_available() or not %s) else 3)" % want_cuda)
    return subprocess.call([str(py), "-c", code], env=child_env(),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0


def check_current_python() -> int:
    """`setup` when the current Python is used: report, install nothing."""
    code = ("import importlib.util as u,sys;"
            "m=[p for p in ('torch','numpy','scipy','matplotlib','yaml','pytest') "
            "if u.find_spec(p) is None];"
            "print('missing packages: '+', '.join(m) if m else 'all packages present');"
            "sys.exit(1 if m else 0)")
    py = need_env()
    say(f"using the current Python ({py}); no environment is built and torch is left alone")
    return subprocess.call([str(py), "-c", code], env=child_env())


def cmd_setup(args) -> int:
    if use_current_python():
        return check_current_python()
    info = detect_gpus()
    indexes = torch_indexes(info)
    want_cuda = indexes[0][0].startswith("cu")
    say(f"GPUs: {[g['name'] for g in info['gpus']] or 'none'}; "
        f"driver CUDA {info['driver_cuda']}; torch builds to try: "
        f"{', '.join(t for t, _ in indexes)}")
    if not args.force and env_works(want_cuda):
        say(f"environment at {ENV} already works on this machine; nothing to do "
            "(use --force to rebuild)")
        return 0
    uv = find_uv()
    if ENV.exists():
        shutil.rmtree(ENV)
    rc = run([uv, "venv", "--python", PY_VERSION, str(ENV)], env=child_env())
    if rc:
        return rc
    py = env_python()
    offline = WHEELS.is_dir() and any(WHEELS.iterdir())
    local = ["--no-index", "--find-links", str(WHEELS)] if offline else []
    if offline:
        say(f"installing from the offline wheel folder {WHEELS}")
        rc = run([uv, "pip", "install", "--python", py, "torch", *local], env=child_env())
    else:
        rc = 1
        for tag, url in indexes:
            src = ["--index-url", url] if url else []
            rc = run([uv, "pip", "install", "--python", py, "torch", *src], env=child_env())
            if rc == 0:
                say(f"installed torch build {tag}")
                break
        if rc:
            # Some networks block download.pytorch.org. PyPI's torch is a CUDA
            # build on Linux but CPU-only on Windows, so say which one this is.
            say("PyTorch index unreachable; falling back to PyPI torch"
                + (" (CPU-only on Windows: GPU runs need the PyTorch index or an "
                   "offline wheel folder)" if IS_WIN else ""))
            rc = run([uv, "pip", "install", "--python", py, "torch"], env=child_env())
    if rc:
        return rc
    rc = run([uv, "pip", "install", "--python", py, "-r", CODE / "requirements.txt", *local],
             env=child_env())
    if rc:
        return rc
    if not env_works(want_cuda):
        say("environment built but torch cannot see the GPU; run `doctor` for details")
        return 4
    say("setup done")
    return 0


def need_env() -> str | Path:
    if use_current_python():
        if getattr(sys, "frozen", False):
            sys.exit("holorun: the .exe has no Python of its own; run "
                     "`python runner/holorun.py --use-current-python ...` instead.")
        return sys.executable
    py = env_python()
    if not py.exists():
        sys.exit("holorun: no environment yet. Run `setup` first (menu option 1).")
    return py


def cmd_doctor(args) -> int:
    info = detect_gpus()
    say(f"host {socket.gethostname()}, {platform.platform()}")
    for g in info["gpus"]:
        say(f"GPU {g['index']}: {g['name']}, {g['mem_mb']} MB")
    if not info["gpus"]:
        say("no NVIDIA GPU found (simulations will run on CPU)")
    py = need_env()
    rc = run([py, "-c", "import torch;print('torch', torch.__version__, 'cuda', "
                       "torch.version.cuda, 'available', torch.cuda.is_available(), "
                       "'devices', torch.cuda.device_count())"], env=child_env())
    if rc:
        return rc
    if args.skip_tests:
        return 0
    return run([py, "-m", "pytest", "-q", "-x", "tests/test_smoke.py",
                "tests/test_batched_equivalence.py", "tests/test_seed_independence.py"],
               cwd=CODE, env=child_env())


def cmd_probe(args) -> int:
    py = need_env()
    return run([py, "-m", "experiments.run_manifest", "--manifest", args.manifest,
                "--probe", "--n-x", str(args.n_x)], cwd=CODE, env=child_env())


def _keep_awake(on: bool) -> None:
    if IS_WIN:
        import ctypes
        flags = 0x80000000 | (0x00000001 if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


def _count_results() -> int:
    return sum(1 for _ in results_root().rglob("*_seed*.json"))


def _code_root_results() -> list[Path]:
    """results_*.json files and results_r1_* folders committed in part2/code."""
    out = list(CODE.glob("results_*.json"))
    for sub in ("results_r1_checkpoints", "results_r1_profiles"):
        out += [f for f in (CODE / sub).rglob("*") if f.is_file()]
    return out


def seed_results_root() -> int:
    """Copy committed results into an external results root, never overwriting.
    Without them aggregate.py would rebuild numbers.tex from the new runs alone,
    and the M1 builder would miss the tuned RSGD weights. No-op by default."""
    dest = results_root()
    src = CODE / "results"
    if dest == src:
        return 0
    have = {f.relative_to(dest) for f in dest.rglob("*") if f.is_file()} if dest.is_dir() else set()
    todo = [(f, f.relative_to(src)) for f in src.rglob("*")
            if f.is_file() and f.suffix != ".tmp"]
    todo += [(f, f.relative_to(CODE)) for f in _code_root_results()]
    todo = [(f, rel) for f, rel in todo if rel not in have]
    for f, rel in todo:
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        shutil.copyfile(f, tmp)
        os.replace(tmp, out)
    if todo:
        say(f"copied {len(todo)} committed result files into {dest}")
    return len(todo)


def cmd_campaign(args) -> int:
    py = need_env()
    info = detect_gpus()
    gpus = ([int(x) for x in args.gpus.split(",")] if args.gpus
            else [g["index"] for g in info["gpus"]])
    cpu = args.cpu or not gpus
    queue = args.queue or (DEFAULT_CPU_QUEUE if cpu else DEFAULT_GPU_QUEUE)
    per_gpu = args.workers_per_gpu
    n = args.workers or (max(1, (os.cpu_count() or 4) // args.threads) if cpu
                         else len(gpus) * per_gpu)
    seed_results_root()
    logs = logs_root()
    logs.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M")
    say(f"queue={queue}  workers={n}  hours={args.hours}  "
        f"{'CPU' if cpu else 'GPUs ' + str(gpus)}  n_x={args.n_x}")
    procs = []
    for i in range(n):
        extra = {}
        cmd = [py, "-u", "-m", "experiments.overnight_runner", "--manifests", queue,
               "--hours", str(args.hours), "--n-x", str(args.n_x),
               "--shard", f"{i}/{n}", "--balanced-shard"]
        if cpu:
            cmd.append("--allow-cpu")
            extra.update(OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                         CUDA_VISIBLE_DEVICES="")
        else:
            extra["CUDA_VISIBLE_DEVICES"] = str(gpus[i % len(gpus)])
        log = open(logs / f"{stamp}_w{i}.log", "w", encoding="utf-8")
        procs.append((subprocess.Popen([str(c) for c in cmd], cwd=CODE, env=child_env(extra),
                                       stdout=log, stderr=subprocess.STDOUT), log))
        say(f"worker {i}/{n} started -> {logs / f'{stamp}_w{i}.log'}")
    (logs / "last_campaign.json").write_text(json.dumps(
        {"started": stamp, "queue": queue, "workers": n, "gpus": gpus, "cpu": cpu,
         "host": socket.gethostname(), "pids": [p.pid for p, _ in procs]}, indent=2))
    _keep_awake(True)
    start_count = _count_results()
    try:
        while any(p.poll() is None for p, _ in procs):
            time.sleep(60)
            alive = sum(p.poll() is None for p, _ in procs)
            say(f"{_dt.datetime.now():%H:%M}  workers alive {alive}/{n}  "
                f"new result files {_count_results() - start_count}")
    except KeyboardInterrupt:
        say("stopping workers (finished jobs are kept; rerun to resume)")
        for p, _ in procs:
            if p.poll() is None:
                p.terminate()
        for p, _ in procs:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
    finally:
        _keep_awake(False)
        for _, log in procs:
            log.close()
    say(f"campaign ended; {_count_results() - start_count} new result files. "
        "Run `pack` to zip them.")
    return 0


def cmd_fits(args) -> int:
    py = need_env()
    seed_results_root()
    scripts = ["experiments/fit_literature_curves.py", "experiments/fit_twin_holdout.py"]
    for name in ("fit_multidataset.py", "predict_cross_k.py", "fit_reciprocity.py"):
        extra = CODE / "experiments" / name
        if extra.exists():
            scripts.append(str(extra.relative_to(CODE)))
    for s in scripts:
        rc = run([py, s], cwd=CODE, env=child_env())
        if rc:
            return rc
    return 0


def cmd_rebuild(args) -> int:
    py = need_env()
    seed_results_root()
    steps = ["analysis/aggregate.py", "scripts/make_numbers_tex.py",
             "analysis/de_confirmation.py", "analysis/wasted_media.py",
             "analysis/sensitivity.py", "scripts/make_numbers_tex.py",
             "scripts/check_claims.py",
             "figures/make_all.py", "scripts/check_consistency.py"]
    if shutil.which("latexmk") or shutil.which("pdflatex"):
        steps += ["scripts/make_lengthcheck.py", "scripts/make_submission_package.py",
                  "scripts/pre_submit_check.py"]
    else:
        say("no LaTeX on this machine: numbers and figures only, no PDFs")
    for s in steps:
        if not (CODE / s).exists():
            say(f"skip {s} (not in this checkout)")
            continue
        rc = run([py, s], cwd=CODE, env=child_env())
        if rc and s in NON_FATAL:
            say(f"{s} reported problems (exit {rc}); continuing so the PDFs show them")
            continue
        if rc:
            say(f"{s} failed (exit {rc})")
            return rc
    return 0


# Steps whose failure is a finding to read, not a reason to stop the build:
# check_claims exits 1 when a sentence of the paper is no longer backed by the
# numbers, and make_submission_package refuses while anything is [PENDING].
NON_FATAL = {"scripts/check_claims.py", "scripts/make_submission_package.py",
             "scripts/pre_submit_check.py"}


def cmd_paper(args) -> int:
    """Everything between 'the CSVs are in' and 'the PDFs are rebuilt'.
    Each stage is skipped by its own flag; every stage is resumable."""
    py = need_env()
    say("1/6  checking the digitized data (scripts/wp0.py check)")
    rc = run([py, "scripts/wp0.py", "check", "--require-gate"], cwd=CODE, env=child_env())
    if rc and not args.preview:
        say("the WP0 gate is not met yet (6 measured series, 3 spatial frequencies, 2 media); "
            "see the list above and data/literature/WP0_CHECKLIST.md. Rerun with --preview "
            "to fit what is there anyway (results are then not for the paper).")
        return rc
    if not args.skip_fits:
        say("2/6  fits: WP1 calibration, WP2 cross-K prediction, WP3 reciprocity (CPU)")
        rc = cmd_fits(args)
        if rc:
            return rc
    if not args.skip_runs:
        say(f"3/6  design runs: L1 (published transport) then P1 (posterior), "
            f"up to {args.hours} h; Ctrl+C is safe, rerun `paper` to resume")
        camp = argparse.Namespace(queue="L1,P1", hours=args.hours, gpus=args.gpus,
                                  workers_per_gpu=args.workers_per_gpu, workers=None,
                                  cpu=args.cpu, threads=4, n_x=args.n_x)
        rc = cmd_campaign(camp)
        if rc:
            return rc
    say("4/6  summaries: analysis/literature_transport.py, analysis/posterior_gain.py")
    for s in ("analysis/literature_transport.py", "analysis/posterior_gain.py"):
        rc = run([py, s], cwd=CODE, env=child_env())
        if rc:
            say(f"{s} failed (exit {rc}); the paper keeps [PENDING] where it would have filled in")
    say("5/6  numbers, claims check, figures, consistency, PDFs (rebuild)")
    rc = cmd_rebuild(args)
    say("6/6  claims check (results/summary/claims_check.md):")
    claims = results_root() / "summary" / "claims_check.json"
    if claims.exists():
        rows = json.loads(claims.read_text())
        for r in rows:
            if r["status"] != "PASS":
                say(f"   [{r['status']}] {r['id']} {r['claim']}: {r['note']}")
        fails = sum(r["status"] == "FAIL" for r in rows)
        say(f"   {sum(r['status'] == 'PASS' for r in rows)}/{len(rows)} claims pass, "
            f"{fails} fail")
        if fails:
            say("   at least one sentence of the paper is not backed by the results: change "
                "the text as each FAIL line says before submitting")
            rc = rc or 3
    return rc


def cmd_pack(args) -> int:
    OUT.mkdir(exist_ok=True)
    name = f"holoforge_results_{socket.gethostname()}_{_dt.datetime.now():%Y%m%d_%H%M}.zip"
    dest = OUT / name
    n = 0
    # Archive names are always the in-repository ones, so the zip unpacks over any clone.
    code, results, logs = CODE.relative_to(ROOT), results_root(), logs_root()
    external = results != CODE / "results"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in results.rglob("*"):
            if f.is_file():
                rel = f.relative_to(results)
                at_code_root = external and rel.parts[0].startswith("results_")
                z.write(f, code / rel if at_code_root else code / "results" / rel)
                n += 1
        for f in logs.rglob("*"):
            if f.is_file():
                z.write(f, code / "logs" / f.relative_to(logs)); n += 1
        for f in _code_root_results():
            if not (external and (results / f.relative_to(CODE)).exists()):
                z.write(f, f.relative_to(ROOT)); n += 1
    say(f"wrote {dest} ({n} files). Unzip it over your repo folder to merge; "
        "result files never overwrite each other (one file per job).")
    return 0


# --------------------------------------------------------------------------- menu
MENU = [
    ("Set up / repair environment for this machine", ["setup"]),
    ("Doctor: check GPUs and run quick tests", ["doctor"]),
    ("Probe: estimate hours for the main grid", ["probe"]),
    ("Run GPU campaign (default queue, 70 h budget)", ["campaign"]),
    ("Run CPU campaign", ["campaign", "--cpu"]),
    ("Run literature twin fits", ["fits"]),
    ("Rebuild numbers and figures", ["rebuild"]),
    ("JOSA B paper: fits, runs, numbers, claims check, PDFs", ["paper"]),
    ("Pack results to carry home", ["pack"]),
]


def menu() -> int:
    print(f"\nHoloForge runner   repo: {ROOT}")
    for i, (label, _) in enumerate(MENU, 1):
        print(f"  {i}. {label}")
    print("  q. quit")
    choice = input("> ").strip().lower()
    if choice in ("q", ""):
        return 0
    try:
        argv = MENU[int(choice) - 1][1]
    except (ValueError, IndexError):
        print("not an option")
        return 1
    rc = main(argv)
    input(f"\nfinished (exit {rc}). Press Enter to close.")
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="holorun", description=__doc__.split("\n")[0])
    ap.add_argument("--use-current-python", action="store_true",
                    help="run with this Python instead of .holoenv (automatic on Kaggle and Colab)")
    sp = ap.add_subparsers(dest="cmd")
    p = sp.add_parser("setup"); p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_setup)
    p = sp.add_parser("doctor"); p.add_argument("--skip-tests", action="store_true")
    p.set_defaults(fn=cmd_doctor)
    p = sp.add_parser("probe"); p.add_argument("--manifest", default="M1A")
    p.add_argument("--n-x", type=int, default=1024); p.set_defaults(fn=cmd_probe)
    p = sp.add_parser("campaign")
    p.add_argument("--queue", help=f"manifests in priority order (GPU default {DEFAULT_GPU_QUEUE})")
    p.add_argument("--hours", type=float, default=70.0)
    p.add_argument("--gpus", help="comma-separated GPU indices (default: all)")
    p.add_argument("--workers-per-gpu", type=int, default=4)
    p.add_argument("--workers", type=int, help="total workers (overrides per-GPU count)")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--threads", type=int, default=4, help="threads per CPU worker")
    p.add_argument("--n-x", type=int, default=1024)
    p.set_defaults(fn=cmd_campaign)
    sp.add_parser("fits").set_defaults(fn=cmd_fits)
    sp.add_parser("rebuild").set_defaults(fn=cmd_rebuild)
    p = sp.add_parser("paper", help="data check, fits, L1/P1 runs, numbers, claims, PDFs")
    p.add_argument("--hours", type=float, default=12.0, help="time budget for the L1/P1 runs")
    p.add_argument("--gpus", help="comma-separated GPU indices (default: all)")
    p.add_argument("--workers-per-gpu", type=int, default=2)
    p.add_argument("--cpu", action="store_true", help="run L1/P1 on CPU (slow)")
    p.add_argument("--n-x", type=int, default=1024)
    p.add_argument("--preview", action="store_true",
                   help="go on even if the WP0 gate is not met (not for submission)")
    p.add_argument("--skip-fits", action="store_true", help="reuse existing fit results")
    p.add_argument("--skip-runs", action="store_true", help="reuse existing L1/P1 results")
    p.set_defaults(fn=cmd_paper)
    sp.add_parser("pack").set_defaults(fn=cmd_pack)
    args = ap.parse_args(argv)
    if args.use_current_python:
        global _CURRENT_PYTHON_FLAG
        _CURRENT_PYTHON_FLAG = True
    if not getattr(args, "fn", None):
        return menu()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
