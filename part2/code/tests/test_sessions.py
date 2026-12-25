"""runner/holorun.py for limited sessions: deadlines, job status, CPU fallback, smoke mode."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_paths_and_platform import CODE, holorun  # noqa: E402,F401

RUNNER = os.path.normpath(os.path.join(CODE, "..", "..", "runner", "holorun.py"))
NUMBERS = os.path.join(CODE, "..", "paper", "numbers.tex")


@pytest.fixture
def runner(holorun, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv("HOLOFORGE_USE_CURRENT_PYTHON", "1")
    monkeypatch.setenv("HOLOFORGE_RESULTS_ROOT", str(tmp_path / "results"))
    monkeypatch.setenv("HOLOFORGE_LOGS_ROOT", str(tmp_path / "logs"))
    monkeypatch.setattr(holorun, "seed_results_root", lambda: 0)
    # detect_gpus runs nvidia-smi through the Popen that some tests replace
    monkeypatch.setattr(holorun, "detect_gpus", lambda: {"driver_cuda": None, "gpus": []})
    return holorun


class FakeWorkers:
    """Stands in for subprocess.Popen: records commands, never finishes by itself
    unless `done` is set."""

    def __init__(self, done=True):
        self.cmds, self.envs, self.done = [], [], done

    def __call__(self, cmd, env=None, **kw):
        self.cmds.append(cmd)
        self.envs.append(env)
        return self

    pid = 0

    def poll(self):
        return 0 if self.done else None


def _opt(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_deadline_arithmetic(runner):
    h = runner.budget_hours
    assert h(None, None, 70) == 70
    assert h(5, None, 70) == 5
    assert h(None, 140, 12) == pytest.approx(2.0)      # 140 - 20 minutes
    assert h(None, 24 * 60, 12) == pytest.approx(24 - 1 / 3)
    assert h(1, 140, 12) == 1                          # the shorter one wins
    assert h(None, 20, 12) == h(None, 5, 12) == h(None, -3, 12) == 0


def test_campaign_passes_deadline_to_the_workers(runner, monkeypatch, capsys):
    fake = FakeWorkers()
    monkeypatch.setattr(runner.subprocess, "Popen", fake)
    monkeypatch.setattr(runner, "job_counts", lambda *a, **k: {"L1": [3, 24]})
    assert runner.cmd_campaign(runner._campaign_args(cpu=True, workers=2, deadline_minutes=80)) == 0
    assert len(fake.cmds) == 2
    assert float(_opt(fake.cmds[0], "--hours")) == pytest.approx(1.0, abs=0.02)
    assert float(_opt(fake.cmds[0], "--chunk-minutes")) == 10
    assert "3 jobs done, 21 left" in capsys.readouterr().out


def test_campaign_starts_nothing_inside_the_margin(runner, monkeypatch, capsys):
    fake = FakeWorkers()
    monkeypatch.setattr(runner.subprocess, "Popen", fake)
    monkeypatch.setattr(runner, "job_counts", lambda *a, **k: {"L1": [3, 24]})
    assert runner.cmd_campaign(runner._campaign_args(cpu=True, workers=2, deadline_minutes=15)) == 0
    assert fake.cmds == []
    assert "3 jobs done, 21 left" in capsys.readouterr().out


def test_workers_still_running_at_the_deadline_are_stopped(runner, monkeypatch):
    fake, stopped = FakeWorkers(done=False), []
    monkeypatch.setattr(runner.subprocess, "Popen", fake)
    monkeypatch.setattr(runner, "DEADLINE_MARGIN_MIN", 1.0)
    monkeypatch.setattr(runner, "DEADLINE_KILL_MIN", 2.0)      # already past
    monkeypatch.setattr(runner, "_stop_workers", stopped.append)
    monkeypatch.setattr(runner, "job_counts", lambda *a, **k: None)
    assert runner.cmd_campaign(runner._campaign_args(cpu=True, workers=1, deadline_minutes=2)) == 0
    assert len(stopped) == 1


def test_stop_workers_reaches_the_grandchildren(runner, tmp_path):
    """overnight_runner runs each chunk in a subprocess; stopping only the
    parent would leave a job running past the deadline."""
    beat = tmp_path / "beat"
    child = f"import time\nwhile True: open({str(beat)!r},'a').write('x'); time.sleep(.1)"
    parent = f"import subprocess,sys; subprocess.run([sys.executable,'-c',{child!r}])"
    p = subprocess.Popen([sys.executable, "-c", parent], start_new_session=os.name != "nt")
    for _ in range(200):
        if beat.exists():
            break
        time.sleep(0.1)
    runner._stop_workers([(p, None)])
    time.sleep(0.5)
    size = beat.stat().st_size
    time.sleep(1.0)
    assert size > 0 and beat.stat().st_size == size


def test_status_counts_on_a_fake_results_tree(runner, tmp_path, capsys):
    sys.path.insert(0, os.path.join(CODE, "experiments"))
    from manifest import build_L1_jobs
    jobs = build_L1_jobs()
    for j in jobs[:5]:
        d = tmp_path / "results" / "L1" / j["config_hash"]
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{j['method_id']}_seed{j['seed']}.json").write_text("{}")
    assert runner.main(["status"]) == 0
    out = capsys.readouterr().out
    assert f"L1 5/{len(jobs)} jobs done, {len(jobs) - 5} left" in out
    assert "P1 has no jobs yet" in out
    assert not (tmp_path / "logs").exists()


def test_cpu_fallback_when_cuda_is_hidden(runner, monkeypatch, capsys):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert runner.cuda_visible(sys.executable) is False
    fake = FakeWorkers()
    monkeypatch.setattr(runner, "detect_gpus",
                        lambda: {"driver_cuda": (12, 4), "gpus": [{"index": 0, "name": "x", "mem_mb": 1}]})
    monkeypatch.setattr(runner, "cuda_visible", lambda py: False)
    monkeypatch.setattr(runner.subprocess, "Popen", fake)
    monkeypatch.setattr(runner, "job_counts", lambda *a, **k: None)
    monkeypatch.setattr(runner.os, "cpu_count", lambda: 9)
    assert runner.cmd_campaign(runner._campaign_args(hours=1)) == 0
    assert len(fake.cmds) == 2                          # max(1, 9 // 4)
    assert "--allow-cpu" in fake.cmds[0] and fake.envs[0]["CUDA_VISIBLE_DEVICES"] == ""
    assert capsys.readouterr().out.count("WARNING") == 1


def test_run_manifest_uses_the_cpu_when_cuda_is_hidden():
    code = ("import sys; sys.path.insert(0,'experiments'); import run_manifest as rm;"
            "d = rm.get_device(); print(d.type, rm.device_name(d))")
    for hidden in ("", "-1"):
        out = subprocess.run([sys.executable, "-c", code], cwd=CODE, capture_output=True, text=True,
                             env=dict(os.environ, CUDA_VISIBLE_DEVICES=hidden), check=True).stdout
        assert out.strip().splitlines()[-1].startswith("cpu cpu:")


def test_workers_for_gpu(runner):
    f = runner.workers_for_gpu
    assert f(None, 16) == 2
    assert f(dict(total_mb=4096, worker_mb=500), 16) == 6     # 3276 // 500
    assert f(dict(total_mb=16384, worker_mb=500), 2) == 2     # Colab: two cores
    assert f(dict(total_mb=4096, worker_mb=9000), 16) == 1


def _digest(*roots):
    h = hashlib.sha256()
    for root in roots:
        root = Path(root)
        for f in sorted(root.rglob("*")) if root.is_dir() else [root]:
            if f.is_file() and "__pycache__" not in f.parts:
                h.update(str(f).encode() + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def test_smoke_leaves_results_and_numbers_untouched(tmp_path):
    watched = [os.path.join(CODE, "results"), NUMBERS, os.path.join(CODE, "figures", "paper"),
               *sorted(Path(CODE).glob("results_*.json"))]
    before = _digest(*watched)
    env = {k: v for k, v in os.environ.items() if k != "HOLOFORGE_RESULTS_ROOT"}
    env.update(HOLOFORGE_USE_CURRENT_PYTHON="1", HOLOFORGE_LOGS_ROOT=str(tmp_path / "logs"),
               PYTHONUTF8="1")
    p = subprocess.run([sys.executable, RUNNER, "paper", "--smoke", "--cpu"], env=env,
                       capture_output=True, text=True, encoding="utf-8")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "SMOKE TEST passed: 4/4 jobs ran" in p.stdout
    assert _digest(*watched) == before
    assert json.loads((tmp_path / "logs" / "last_campaign.json").read_text())["cpu"] is True
