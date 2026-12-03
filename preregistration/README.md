# Pre-declared analyses

Each file holds an analysis design and its predictions, word for word as written in the project's
working log, in the commit where it was written and before the numbers it predicts existed. The rest of
that log is not public. Where a design was amended before its run, the file changes in the amending
commit, so `git log -p -- preregistration/<file>` shows every version with its date.

| File | Written in | Amended before the run in |
|---|---|---|
| `2026-10-12_hubness-correction.md` | `723dc47` (2026-10-12) | |
| `2026-10-12_revision-R1-R5.md` | `2fa87b7` (2026-10-12) | `a9b02fb` (R3 method), `edeac43` (R4c design and prediction) |
| `2026-10-14_C8-extra-checks.md` | `263d4e9` (2026-10-14) | `79512b2`, `0b2470f` (X3 protocol) |
| `2026-10-17_C10-kaduk-external-set.md` | `d33d600` (2026-10-17) | |
| `2026-12-01_J1-open-model-and-external-baseline.md` | `699cb1f` (2026-12-01) | |

J1 was timestamped in a restricted Zenodo record, 10.5281/zenodo.24781988 (2026-12-03), with `scripts/56_xtalnet_embed.py`
at `fab283c`; the deposit came after the J1a run (2026-12-02/03) and before the J1b run. Its earlier public timestamp is
the push of `699cb1f` on 2026-12-01.

Pointers to unpublished files in the R1-R5 file are replaced with `[…]`; nothing else is changed.

The repository history was rewritten on 2026-12-01 (old-to-new commit table:
`docs/history-rewrite-2026-12-01.md`). The original history, with its original commit IDs, is archived
with restricted access at https://doi.org/10.5281/zenodo.24734457 and is available to editors and
referees on request.
