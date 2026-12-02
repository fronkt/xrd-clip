"""JCIM revision: train/val/test split and polymorph families for a COD-only model (preregistration/cod-model-2026-12-01.md).

The CSD-trained checkpoints cannot be released (CSD licence), so the open replica (Section 2.6) gets its own model trained
only on the 108,902 COD library entries, with the CSD recipe unchanged. Two parts of the CSD recipe need a stand-in:

  groups    the CSD split groups entries by Murcko scaffold (from CSD SMILES). COD CIFs carry no SMILES, so entries are
            grouped by their sum formula (COD `formula` field, H included): polymorphs and redeterminations of one
            compound share a formula and so never straddle a split. This is weaker than a scaffold split (analogues with
            different formulas can sit in different splits); it is stated as a deviation.
  families  the CSD families are refcode stems with redeterminations collapsed at clean-pattern correlation >= 0.99
            (xrdclip.data.dedup). Here the formula group plays the role of the stem, with the same 0.99 rule, plus one
            more merge: COD holds many temperature series, whose patterns fall below 0.99 because the cell expands, and
            these would otherwise become each other's hard negatives. Two entries of a group whose primitive reduced
            cells agree within the same-form window of the COD answer sets (Section 2.6: volume within 6 %, sorted
            lengths within 5 %) are merged as one form.

Like the CSD split, the measured-pattern answers are NOT held out; the manifest counts how many land in each split.

  python scripts/57_cod_split.py [--sticks cod/sticks] [--meta <data>/cod/library_meta.json] [--out refcodes/cod]
Writes cod_{train,val,test}.txt, cod_families.json (polymorph_families.json schema) and cod_split_manifest.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from xrdclip.data import augment as A  # noqa: E402
from xrdclip.data.dataset import StickStore  # noqa: E402
from xrdclip.data.dedup import DUP_THRESHOLD, _UnionFind  # noqa: E402
from xrdclip.data.splits import split_groups  # noqa: E402

DATA = "C:/Users/frank/xrd-clip-data/cod"


def formula_key(raw: str) -> str:
    """'- C22 H25 Cl N2 O8 -' -> 'C22H25ClN2O8' (element order as Hill-sorted tokens; '' if unparseable)."""
    toks = re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", (raw or "").replace("-", " "))
    if not toks:
        return ""
    counts: dict[str, float] = {}
    for el, n in toks:
        counts[el] = counts.get(el, 0.0) + (float(n) if n else 1.0)
    order = sorted(counts, key=lambda e: (e != "C", e != "H", e))   # Hill order
    return "".join(f"{e}{counts[e]:g}" for e in order)


_S31 = None


def cell_of(row: dict):
    """Primitive Niggli cell of a COD metadata row via scripts/31's reduced_cell (centring from the H-M symbol)."""
    global _S31
    if _S31 is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("s31", os.path.join(os.path.dirname(__file__), "31_cod_library.py"))
        _S31 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_S31)
    if not row or not row.get("sg"):
        return None
    rc = _S31.reduced_cell({**row, "sgHall": row["sg"].strip()[:1]})
    return None if rc is None else (sorted(rc[0][:3]), rc[1])


def same_cell(x, y) -> bool:
    """The same-form window of the COD answer sets: reduced volume within 6 %, sorted reduced lengths within 5 %."""
    if x is None or y is None:
        return False
    return abs(x[1] / y[1] - 1) <= 0.06 and all(abs(p / q - 1) <= 0.05 for p, q in zip(x[0], y[0]))


def load_refcodes(sticks_dir: str) -> "list[str]":
    out: list[str] = []
    for path in sorted(glob.glob(os.path.join(sticks_dir, "*.npz"))):
        with np.load(path, allow_pickle=True) as z:
            out.extend(z["refcode"].tolist())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sticks", default="cod/sticks")
    ap.add_argument("--meta", default=os.path.join(DATA, "library_meta.json"))
    ap.add_argument("--truth", default=os.path.join(DATA, "cod_truth.json"))
    ap.add_argument("--out", default="refcodes/cod")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    refcodes = load_refcodes(args.sticks)
    meta = json.load(open(args.meta))
    print(f"[57] {len(refcodes):,} COD entries with sticks")

    groups: dict[str, list[str]] = {}
    n_nokey = 0
    for rc in refcodes:
        key = formula_key(meta.get(rc, {}).get("formula", ""))
        if not key:
            n_nokey += 1
            key = f"__nogroup__{rc}"
        groups.setdefault(key, []).append(rc)
    print(f"[57] {len(groups):,} formula groups ({n_nokey} entries without a parseable formula -> singletons)")

    # families: collapse PXRD-degenerate entries (redeterminations) inside each formula group, as dedup.py does per stem
    store = StickStore(args.sticks, refcodes=set(rc for g in groups.values() if len(g) > 1 for rc in g))
    families: dict[str, list[str]] = {}
    n_struct = 0
    n_merge_cell = 0      # pairs merged by either rule (union calls), for the log
    for key, members in groups.items():
        if len(members) < 2:
            continue
        pats = [A.standardize(A.render_sticks(store[rc], A.CLEAN)) for rc in members]
        cells = [cell_of(meta.get(rc, {})) for rc in members]
        uf = _UnionFind(len(members))
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                if float(np.dot(pats[a], pats[b]) / A.N_POINTS) >= DUP_THRESHOLD or same_cell(cells[a], cells[b]):
                    uf.union(a, b)
                    n_merge_cell += 1
        classes: dict[int, list[str]] = {}
        for i, rc in enumerate(members):
            classes.setdefault(uf.find(i), []).append(rc)
        if len(classes) >= 2:
            reps = sorted(min(v, key=int) for v in classes.values())
            families[key] = reps
            n_struct += len(reps)
    print(f"[57] {len(families):,} polymorph families / {n_struct:,} distinguishable structures "
          f"({n_merge_cell:,} same-form pair merges, pattern or cell rule)")

    (tr, va, te), counts = split_groups(groups, seed=args.seed)
    print(f"[57] train/val/test = {counts[0]:,} / {counts[1]:,} / {counts[2]:,}")

    os.makedirs(args.out, exist_ok=True)
    for name, rcs in (("train", tr), ("val", va), ("test", te)):
        with open(os.path.join(args.out, f"cod_{name}.txt"), "w") as fh:
            fh.write("\n".join(sorted(rcs, key=int)) + "\n")
    with open(os.path.join(args.out, "cod_families.json"), "w") as fh:
        json.dump({"description": "COD polymorph families for the COD-only model (scripts/57_cod_split.py). Key = sum "
                                  "formula (compound stand-in); value = one representative COD id per DISTINGUISHABLE "
                                  "structure (clean-pattern corr < 0.99). COD ids only (CC0).",
                   "n_families": len(families), "n_polymorph_structures": n_struct, "families": families}, fh, indent=1)

    # where the measured-pattern answers sit (not held out, as in the CSD split)
    split_of = {rc: s for s, rcs in (("train", tr), ("val", va), ("test", te)) for rc in rcs}
    truth = json.load(open(args.truth))
    ans = {"train": 0, "val": 0, "test": 0, "not_in_library": 0}
    pat = {"train": 0, "val": 0, "test": 0, "none": 0}
    for t in truth:
        ids = [s["cod_id"] for s in t.get("same_form", [])]
        for cid in ids:
            ans[split_of.get(cid, "not_in_library")] += 1
        where = {split_of[c] for c in ids if c in split_of}
        pat["train" if "train" in where else "val" if "val" in where else "test" if "test" in where else "none"] += 1
    manifest = {"n_entries": len(refcodes), "n_groups": len(groups), "n_nokey": n_nokey, "seed": args.seed,
                "counts": dict(zip(("train", "val", "test"), counts)), "n_families": len(families),
                "n_family_structures": n_struct, "family_rule": "clean corr >= 0.99 or reduced cell within 6 % vol / 5 % "
                "lengths", "answer_entries_by_split": ans,
                "patterns_with_a_same_form_answer_in": pat}
    with open(os.path.join(args.out, "cod_split_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
