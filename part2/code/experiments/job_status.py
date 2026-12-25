"""
How many jobs of each manifest are done, from the manifest builders and the
result files on disk. Runs nothing. The last line printed is JSON
{"L1": [done, total], ...}, which runner/holorun.py reads.

Usage: python -m experiments.job_status --manifests L1,P1
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_manifest as rm
from overnight_runner import jobs_remaining


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", default="L1,P1")
    ap.add_argument("--n-x", type=int, default=1024)
    ap.add_argument("--n-iters", type=int, default=800)
    ap.add_argument("--converge-tol", type=float, default=1e-4)
    ap.add_argument("--shard", default=None, help="'i/N', balanced as in the campaign")
    args = ap.parse_args(argv)
    rm.SHARD_BALANCED = True
    shard = tuple(int(v) for v in args.shard.split("/")) if args.shard else None
    counts = {m: jobs_remaining(m, args.n_x, args.n_iters, args.converge_tol, shard)
              for m in args.manifests.split(",")}
    print(json.dumps(counts))
    return counts


if __name__ == "__main__":
    main()
