"""paths.py, and how runner/holorun.py picks its folders, platform and Python."""
import importlib.util
import os
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

CODE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)

import paths  # noqa: E402

VARS = ["HOLOFORGE_RESULTS_ROOT", "HOLOFORGE_LOGS_ROOT", "HOLOFORGE_USE_CURRENT_PYTHON",
        "HOLOFORGE_ROOT", "KAGGLE_KERNEL_RUN_TYPE", "COLAB_RELEASE_TAG"]


@pytest.fixture
def holorun(monkeypatch):
    for v in VARS:
        monkeypatch.delenv(v, raising=False)
    spec = importlib.util.spec_from_file_location(
        "holorun_under_test", os.path.join(CODE, "..", "..", "runner", "holorun.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _same(a, b):
    return os.path.normcase(os.path.normpath(str(a))) == os.path.normcase(os.path.normpath(str(b)))


def test_defaults_are_the_old_paths(holorun):
    assert _same(paths.results_root(), os.path.join(CODE, "results"))
    assert _same(paths.logs_root(), os.path.join(CODE, "logs"))
    assert _same(paths.data_root(), os.path.join(CODE, "data"))
    assert _same(paths.paper_root(), os.path.join(CODE, "..", "paper"))
    assert _same(paths.summary_dir(), os.path.join(CODE, "results", "summary"))
    assert _same(paths.result_json("results_rcwa.json"), os.path.join(CODE, "results_rcwa.json"))
    assert _same(holorun.results_root(), paths.results_root())
    assert _same(holorun.logs_root(), paths.logs_root())
    assert holorun.seed_results_root() == 0


def test_env_moves_results_and_logs_only(holorun, monkeypatch, tmp_path):
    monkeypatch.setenv("HOLOFORGE_RESULTS_ROOT", str(tmp_path / "r"))
    monkeypatch.setenv("HOLOFORGE_LOGS_ROOT", str(tmp_path / "l"))
    assert _same(paths.results_root(), tmp_path / "r")
    assert _same(paths.summary_dir(), tmp_path / "r" / "summary")
    assert _same(paths.result_json("results_rcwa.json"), tmp_path / "r" / "results_rcwa.json")
    assert _same(paths.logs_root(), tmp_path / "l")
    assert _same(paths.data_root(), os.path.join(CODE, "data"))
    assert _same(paths.paper_root(), os.path.join(CODE, "..", "paper"))
    assert _same(holorun.results_root(), paths.results_root())
    assert _same(holorun.logs_root(), paths.logs_root())


def test_child_env_passes_absolute_roots(holorun, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOLOFORGE_RESULTS_ROOT", "r")   # children run in another folder
    env = holorun.child_env()
    assert _same(env["HOLOFORGE_RESULTS_ROOT"], tmp_path / "r")
    assert _same(env["HOLOFORGE_LOGS_ROOT"], os.path.join(CODE, "logs"))


def test_child_env_with_defaults_keeps_code_root_files_in_place(holorun, monkeypatch):
    monkeypatch.setenv("HOLOFORGE_RESULTS_ROOT", holorun.child_env()["HOLOFORGE_RESULTS_ROOT"])
    assert _same(paths.result_json("results_rcwa.json"), os.path.join(CODE, "results_rcwa.json"))


def test_detect_platform(holorun, monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda n, *a: None if n == "google.colab" else real(n, *a))
    assert holorun.detect_platform() == "local"
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-x")
    assert holorun.detect_platform() == "colab"
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert holorun.detect_platform() == "kaggle"
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE")
    monkeypatch.delenv("COLAB_RELEASE_TAG")
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: object())
    assert holorun.detect_platform() == "colab"


def test_need_env_with_flag_env_and_platform(holorun, monkeypatch, tmp_path):
    monkeypatch.setattr(holorun, "ENV", tmp_path / "no_such_env")
    monkeypatch.setattr(holorun, "detect_platform", lambda: "local")
    with pytest.raises(SystemExit):
        holorun.need_env()
    seen = []
    monkeypatch.setattr(holorun, "cmd_pack", lambda args: seen.append(holorun.need_env()) or 0)
    holorun.main(["--use-current-python", "pack"])
    assert seen == [sys.executable]
    monkeypatch.setattr(holorun, "_CURRENT_PYTHON_FLAG", False)
    monkeypatch.setenv("HOLOFORGE_USE_CURRENT_PYTHON", "1")
    assert holorun.need_env() == sys.executable
    monkeypatch.delenv("HOLOFORGE_USE_CURRENT_PYTHON")
    monkeypatch.setattr(holorun, "detect_platform", lambda: "kaggle")
    assert holorun.need_env() == sys.executable


def _fake_repo(holorun, monkeypatch, tmp_path):
    code = tmp_path / "repo" / "part2" / "code"
    for rel in ("results/M1/h/MIL_seed0.json", "results/summary/x.json", "results_rcwa.json"):
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        (code / rel).write_text("committed")
    monkeypatch.setattr(holorun, "ROOT", tmp_path / "repo")
    monkeypatch.setattr(holorun, "CODE", code)
    monkeypatch.setattr(holorun, "OUT", tmp_path / "out")
    ext = tmp_path / "drive"
    monkeypatch.setenv("HOLOFORGE_RESULTS_ROOT", str(ext))
    monkeypatch.setenv("HOLOFORGE_LOGS_ROOT", str(tmp_path / "logs"))
    return ext


def test_seed_never_overwrites(holorun, monkeypatch, tmp_path):
    ext = _fake_repo(holorun, monkeypatch, tmp_path)
    (ext / "summary").mkdir(parents=True)
    (ext / "summary" / "x.json").write_text("newer")
    assert holorun.seed_results_root() == 2
    assert (ext / "summary" / "x.json").read_text() == "newer"
    assert (ext / "results_rcwa.json").exists()
    assert holorun.seed_results_root() == 0


def test_count_and_pack_use_the_external_root(holorun, monkeypatch, tmp_path):
    ext = _fake_repo(holorun, monkeypatch, tmp_path)
    (ext / "L1" / "h").mkdir(parents=True)
    (ext / "L1" / "h" / "MIL_seed0.json").write_text("new")
    (ext / "results_rcwa.json").write_text("new")
    assert holorun._count_results() == 1
    holorun.cmd_pack(SimpleNamespace())
    archive, = Path(tmp_path / "out").glob("*.zip")
    with zipfile.ZipFile(archive) as z:
        assert sorted(z.namelist()) == ["part2/code/results/L1/h/MIL_seed0.json",
                                        "part2/code/results_rcwa.json"]
        assert z.read("part2/code/results_rcwa.json") == b"new"
