"""J1a secondary (preregistration/2026-12-01_J1-open-model-and-external-baseline.md): simulated retrieval on cod_test.

Queries are the entries of one COD split (default refcodes/cod/cod_test.txt, 10,890), rendered two ways with the
training code's own dataset: clean (augment off, as train.py's --val_mode clean loader) and degraded (the fixed
validation draw train.py makes for --val_mode degraded: augment on, A.Ranges(), A.Realism(), fixed=True, seed 12345;
the draw depends only on (seed, index), so the order of --refs fixes it). Two scores per condition:

  in-batch      top-1 within consecutive batches of 512 in file order, last partial batch dropped, i.e. train.py's
                validation metric (batch_topk_accuracy on pattern x structure cosines; the temperature does not change
                the argmax). Run on refcodes/cod/cod_val.txt it must reproduce the run's last val_top1 (pipeline check;
                the structure side here comes from scripts/44's CPU embeddings, in training from the GPU forward).
  full library  0-based rank of the query's own entry among all 108,902 COD library structure embeddings (--emb_dir,
                written by scripts/44 --structures_only); top-1, top-10, median rank (1-based in the JSON).

  XRD_STICK_DIRS=cod/sticks PYTHONPATH=src python scripts/58_cod_sim_retrieval.py --ckpt runs/cod_sym_s0/best.pt \
      --emb_dir cache/real_bench_cod_cod_sym_s0 [--refs refcodes/cod/cod_val.txt] --out results/j1/<name>.json
Writes the JSON and <out>.ranks.npz (per-query full-library ranks, refcodes in --refs order).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from importlib import import_module

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
bench = import_module("19_real_bench")

BATCH = 512          # train.py --batch_size of the run
VAL_SEED = 12345     # train.py's fixed degraded validation draw


def library(emb_dir: str) -> "tuple[list[str], np.ndarray]":
    rc, emb = [], []
    for path, n, _ in bench.shard_table(None):
        with np.load(path, allow_pickle=True) as z:
            rc += [str(x) for x in z["refcode"][:n]]
        name = f"emb_{os.path.basename(os.path.dirname(path))}_{os.path.basename(path)[:-4]}_{n}.npy"
        emb.append(np.load(os.path.join(emb_dir, name)))
    emb = np.concatenate(emb).astype(np.float32)
    assert len(rc) == len(emb), (len(rc), emb.shape)
    return rc, emb / np.linalg.norm(emb, axis=1, keepdims=True)


@torch.no_grad()
def pattern_embeddings(model, store, refs, degraded: bool, workers: int) -> np.ndarray:
    from xrdclip.data import augment as A
    from xrdclip.data.dataset import ContrastiveXRDDataset, collate
    if degraded:
        ds = ContrastiveXRDDataset(store, refs, augment=True, ranges=A.Ranges(), realism=A.Realism(), fixed=True,
                                   seed=VAL_SEED)
    else:
        ds = ContrastiveXRDDataset(store, refs, augment=False)
    out = []
    for b in DataLoader(ds, batch_size=256, shuffle=False, num_workers=workers, collate_fn=collate):
        out.append(model.encode_pattern(b["pattern"]).numpy())
    p = np.concatenate(out).astype(np.float32)
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def main() -> int:
    from xrdclip.data.dataset import StickStore
    from xrdclip.models.clip import batch_topk_accuracy, load_checkpoint

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--emb_dir", required=True)
    ap.add_argument("--refs", default="refcodes/cod/cod_test.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    assert bench.STICK_DIRS == ("cod/sticks",), f"set XRD_STICK_DIRS=cod/sticks (got {bench.STICK_DIRS})"
    bench.unthrottle()
    torch.set_num_threads(args.threads)

    refs = [ln.strip() for ln in open(args.refs) if ln.strip()]
    lib_rc, lib = library(args.emb_dir)
    idx = {r: i for i, r in enumerate(lib_rc)}
    own = np.array([idx[r] for r in refs])
    model = load_checkpoint(args.ckpt).eval()
    store = StickStore("cod/sticks", refcodes=set(refs))
    print(f"[58] {len(refs):,} queries from {args.refs}; library {len(lib_rc):,}", flush=True)

    res = {"ckpt": args.ckpt, "emb_dir": args.emb_dir, "refs": args.refs, "n_queries": len(refs),
           "n_library": len(lib_rc), "batch": BATCH, "val_seed": VAL_SEED}
    ranks_out = {"refcodes": np.array(refs)}
    for cond in ("clean", "degraded"):
        t0 = time.time()
        P = pattern_embeddings(model, store, refs, cond == "degraded", args.workers)
        S_own = lib[own]
        nb = len(refs) // BATCH
        inb = [batch_topk_accuracy(torch.from_numpy(P[k * BATCH:(k + 1) * BATCH] @ S_own[k * BATCH:(k + 1) * BATCH].T))
               for k in range(nb)]
        ranks = np.empty(len(refs), np.int64)
        for lo in range(0, len(refs), 1024):
            s = P[lo:lo + 1024] @ lib.T
            ranks[lo:lo + 1024] = (s > s[np.arange(len(s)), own[lo:lo + 1024]][:, None]).sum(1)
        res[cond] = {"inbatch_top1": float(np.mean([a["top1"] for a in inb])),
                     "inbatch_top5": float(np.mean([a["top5"] for a in inb])), "inbatch_n_batches": nb,
                     "full_top1": float((ranks == 0).mean()), "full_top10": float((ranks < 10).mean()),
                     "full_median_rank": float(np.median(ranks) + 1)}
        ranks_out[cond] = ranks
        print(f"[58] {cond}: {json.dumps(res[cond])} ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1)
    np.savez_compressed(args.out[:-5] + ".ranks.npz", **ranks_out)
    print(f"[58] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
