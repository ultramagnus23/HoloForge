"""
GPU memory one campaign worker needs: run_manifest.probe's approach (one
representative job per method), cut to a few iterations because peak memory
does not depend on their number. The last line printed is JSON
{"total_mb": ..., "worker_mb": ...}, which runner/holorun.py reads.

worker_mb = the largest amount PyTorch reserved for any method, plus what the
CUDA context itself takes (device use now, minus use before this process
started, minus what PyTorch holds).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import run_manifest as rm
from manifest import BUILDERS

PROBE_ITERS = 5


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="L1")
    ap.add_argument("--n-x", type=int, default=1024)
    ap.add_argument("--used-before-mb", type=float, default=0.0)
    args = ap.parse_args(argv)
    device = rm.assert_gpu_and_report()
    first = {}
    for job in BUILDERS[args.manifest](n_x=args.n_x, n_iters=PROBE_ITERS):
        first.setdefault(job["method_id"], job)
    peak = 0.0
    for job in first.values():
        rm.run_job(job, device, commit="probe")
        peak = max(peak, torch.cuda.max_memory_reserved(device) / 2**20)
    free, total = (v / 2**20 for v in torch.cuda.mem_get_info(device))
    context = max(0.0, total - free - args.used_before_mb
                  - torch.cuda.memory_reserved(device) / 2**20)
    print(json.dumps(dict(total_mb=round(total), worker_mb=round(peak + context),
                          torch_peak_mb=round(peak), context_mb=round(context))))


if __name__ == "__main__":
    main()
