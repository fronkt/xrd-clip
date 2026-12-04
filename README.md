# xrd-clip

**A benchmark of crystal structure retrieval from measured powder X-ray diffraction patterns of organic crystals.**

Code, benchmark definition and results for F. Cai, "Benchmarking crystal structure retrieval from measured powder
patterns of organic crystals" (an earlier version is available as a preprint: https://doi.org/10.26434/chemrxiv.15012789/v1).

The benchmark ranks 188 measured patterns of 121 organic compounds from opXRD against 309,080 simulated entries of
the Cambridge Structural Database (CSD), with answer sets that separate an independent single-crystal reference
from self-retrieval of the entry refined against the pattern. It scores classical profile matching (Pearson, WCC,
a shift-tolerant ln q scan, critic2's variable-cell re-rank), a symmetry-aware contrastive model trained on
simulated patterns, and XtalNet as released; an open replica built from the Crystallography Open Database (COD)
repeats the any-same-form test without a CSD licence, including a model trained on the COD alone.

- **Author:** Frank Cai, Purdue University (ORCID 0009-0003-0041-1459).
- **Data deposit (all versions):** https://doi.org/10.5281/zenodo.23446289

## Layout

| Path | Contents |
|---|---|
| `src/xrdclip/` | pattern simulation, measurement effects, encoders, training, evaluation |
| `scripts/` | numbered pipeline steps: library, benchmark, scores, re-ranks, controls, numbers; `scripts/box/` holds cluster job scripts |
| `refcodes/` | CSD refcode lists and splits (no structures), label corrections, the COD split and polymorph families |
| `results/` | aggregate results and per-pattern ranks (refcodes and COD ids only); `results/j1/` = the COD-trained model and XtalNet |
| `preregistration/` | analysis designs and predictions, each in the commit where it was fixed before its numbers existed |
| `tests/` | unit tests (`PYTHONPATH=src python -m pytest tests`) |
| `docs/` | data sources; the commit-ID table of the history rewrites |
| `configs/`, `talk/` | training settings; a conference talk |

## Data

The CSD licence does not allow redistribution of structures or of patterns simulated from them, so the repository
and the deposit hold refcodes, answer sets and ranks only; anyone with a CSD licence regenerates the library from
the refcode lists. The COD replica (CC0 structures), its simulated library, answer sets, ranks and the COD-trained
checkpoint are in the Zenodo deposit. The opXRD patterns are from Zenodo record 10.5281/zenodo.15298026 (CC BY 4.0).

## Licence

Code: MIT (see `LICENSE`). Results, refcode lists and other data files written by this project: CC BY 4.0.
