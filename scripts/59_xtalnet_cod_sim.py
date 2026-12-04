"""J1b secondary (preregistration/2026-12-01_J1-open-model-and-external-baseline.md): XtalNet on simulated cod_test.

The counterpart of scripts/58 for the released XtalNet CPCP checkpoint. Each query is the clean simulated pattern of a
cod_test entry, in XtalNet's own input format: the entry's primitive Niggli cell (scripts/56 cell_atoms, the same cell
its library embedding was made from) simulated with pymatgen at Cu K-alpha1 on 2theta 3-30 deg, rendered with the
benchmark's clean profile (augment.CLEAN) on XtalNet's 0.02 deg grid, then XtalNet's own normalisation and peak picking
(scripts/56 peak_tokens). Only the clean condition is run: it is the format XtalNet was trained on, so it is the most
favourable case for it; the degraded draw of scripts/58 is defined on our 5-50 deg grid and has no XtalNet counterpart.

Scores, as scripts/58: in-batch top-1 within consecutive batches of 512 in --refs order (last partial batch dropped)
and the 0-based rank of the query's own entry among all 108,902 XtalNet COD library embeddings (--emb_dir, written by
scripts/56 lib on Anvil).

  XRD_STICK_DIRS=cod/sticks PYTHONPATH=src python scripts/59_xtalnet_cod_sim.py --emb_dir cache/xtalnet_hmof400_cod \
      --out results/j1/xtalnet_cod_sim_retrieval_test.json
Writes the JSON and <out>.ranks.npz (per-query full-library ranks, refcodes in --refs order).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
bench = import_module("19_real_bench")
x56 = import_module("56_xtalnet_embed")

BATCH = 512


def tokens(rec: dict) -> "tuple[np.ndarray, np.ndarray, int]":
    from xrdclip.data import augment as A
    cell = x56.cell_atoms(rec)
    sticks = x56.simulate(cell, float(x56.XGRID[0]), float(x56.XGRID[-1]))
    pos, h = x56.peak_tokens(A.render_sticks(sticks, A.CLEAN, grid=x56.XGRID.astype(np.float32)))
    return pos, h, len(cell["z"])


def main() -> int:
    from xrdclip.models.clip import batch_topk_accuracy

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", default="D:/xrd-clip/xtalnet/ckpt/ckpt/hmof_400/CPCP/hmof_400_cpcp.ckpt")
    ap.add_argument("--emb_dir", required=True)
    ap.add_argument("--refs", default="refcodes/cod/cod_test.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    assert bench.STICK_DIRS == ("cod/sticks",), f"set XRD_STICK_DIRS=cod/sticks (got {bench.STICK_DIRS})"
    bench.unthrottle()
    torch.set_num_threads(args.threads)

    man = json.load(open(os.path.join(args.emb_dir, "manifest.json")))
    assert man["stick_dirs"] == ["cod/sticks"] and man["ckpt"] == os.path.basename(args.ckpt), man
    lib_args = argparse.Namespace(emb_dir=args.emb_dir, limit=None, shard=None)
    lib_rc, lib, _ = x56.library(lib_args)
    lib = lib.astype(np.float32)
    assert np.allclose(np.linalg.norm(lib[:1000], axis=1), 1, atol=1e-4)
    refs = [ln.strip() for ln in open(args.refs) if ln.strip()]
    idx = {r: i for i, r in enumerate(lib_rc)}
    own = np.array([idx[r] for r in refs])

    t0 = time.time()
    want = set(refs)
    recs = {}
    for path, n, _ in bench.shard_table(None):
        with np.load(path, allow_pickle=True) as z:
            rc = [str(x) for x in z["refcode"][:n]]
        for r, rec in zip(rc, bench.load_records(path, 0, n, bench.EMBED_FIELDS)):
            if r in want:
                recs[r] = rec
    assert len(recs) == len(refs)
    with ProcessPoolExecutor(args.workers) as ex:
        toks = list(ex.map(tokens, [recs[r] for r in refs], chunksize=32))
    t1 = time.time()
    print(f"[59] {len(refs):,} queries simulated in {t1 - t0:.0f} s; library {len(lib_rc):,}", flush=True)

    model = x56.load_model(args.ckpt, "cpu")
    P = x56.encode_tokens(model, [(p, h) for p, h, _ in toks], "cpu").astype(np.float32)
    n_peaks = np.array([len(p) for p, _, _ in toks])
    print(f"[59] encoded in {time.time() - t1:.0f} s; peaks per pattern median {np.median(n_peaks):.0f} "
          f"(min {n_peaks.min()}, max {n_peaks.max()})", flush=True)

    S_own = lib[own]
    nb = len(refs) // BATCH
    inb = [batch_topk_accuracy(torch.from_numpy(P[k * BATCH:(k + 1) * BATCH] @ S_own[k * BATCH:(k + 1) * BATCH].T))
           for k in range(nb)]
    ranks = np.empty(len(refs), np.int64)
    for lo in range(0, len(refs), 1024):
        s = P[lo:lo + 1024] @ lib.T
        ranks[lo:lo + 1024] = (s > s[np.arange(len(s)), own[lo:lo + 1024]][:, None]).sum(1)
    res = {"model": "XtalNet CPCP (Lai et al. 2025), released checkpoint", "ckpt": man["ckpt"],
           "emb_dir": args.emb_dir, "refs": args.refs, "n_queries": len(refs), "n_library": len(lib_rc),
           "batch": BATCH, "query_peaks": {"median": float(np.median(n_peaks)), "min": int(n_peaks.min())},
           "clean": {"inbatch_top1": float(np.mean([a["top1"] for a in inb])),
                     "inbatch_top5": float(np.mean([a["top5"] for a in inb])), "inbatch_n_batches": nb,
                     "inbatch_chance_top1": 1 / BATCH,
                     "full_top1": float((ranks == 0).mean()), "full_top10": float((ranks < 10).mean()),
                     "full_median_rank": float(np.median(ranks) + 1),
                     "full_chance_median_rank": (len(lib_rc) + 1) / 2}}
    print(f"[59] clean: {json.dumps(res['clean'])}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1)
    np.savez_compressed(args.out[:-5] + ".ranks.npz", refcodes=np.array(refs), clean=ranks,
                        n_cell=np.array([n for _, _, n in toks], np.int32), n_peaks=n_peaks.astype(np.int32))
    print(f"[59] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
