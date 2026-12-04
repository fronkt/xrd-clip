"""Median first-correct rank of a random ordering, for the CSD benchmark and the open replica (J1 context numbers).

scripts/48's pooled formula: pattern q with m correct entries among N rankable ones has P(rank > k) = C(N-k, m) / C(N, m);
the pooled median solves mean_q P_q(rank > k) = 1/2. Run once per library; results are merged into one JSON.
  PYTHONPATH=src python scripts/60_random_median.py --name csd
  XRD_STICK_DIRS=cod/sticks PYTHONPATH=src python scripts/60_random_median.py --name cod \
      --truth C:/Users/frank/xrd-clip-data/cod/opxrd_truth_cod.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import import_module

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
bench = import_module("19_real_bench")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--truth", default=f"{bench.DATA}/opxrd/opxrd_truth.json")
    ap.add_argument("--patterns", default=f"{bench.DATA}/opxrd/opxrd_cnrs_organic.json")
    ap.add_argument("--out", default="results/j1/random_median_ranks.json")
    args = ap.parse_args()
    rc = []
    for path, n, _ in bench.shard_table(None):
        with np.load(path, allow_pickle=True) as z:
            rc += [str(x) for x in z["refcode"][:n]]
    qinfo, _, _ = bench.build_queries(args.truth, args.patterns, {r: i for i, r in enumerate(rc)})
    res = {"stick_dirs": list(bench.STICK_DIRS), "n_library": len(rc)}
    for td in ("std", "sc"):
        nm = [(len(rc) - len(set(q["sets"][td][1])), len(set(q["sets"][td][0]))) for q in qinfo if len(q["sets"][td][0])]

        def p_gt(k):
            return np.mean([np.exp(np.sum(np.log1p(-k / (N - np.arange(m))))) if k < N - m + 1 else 0.0 for N, m in nm])
        lo, hi = 0, len(rc)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if p_gt(mid) > 0.5 else (lo, mid)
        res[td] = {"n_patterns": len(nm), "random_median_rank": hi}
    out = json.load(open(args.out)) if os.path.exists(args.out) else {}
    out[args.name] = res
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(args.name, res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
