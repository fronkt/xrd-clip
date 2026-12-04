# Pre-declared analyses

Each file holds an analysis design and its predictions, word for word as written in the project's
working log, in the commit where it was written and before the numbers it predicts existed. The rest of
that log is not public. Where a design was amended before its run, the file changes in the amending
commit, so `git log -p -- preregistration/<file>` shows every version with its date.

| File | Written in | Amended before the run in |
|---|---|---|
| `2026-10-12_hubness-correction.md` | `8c8581c` (2026-10-12) | |
| `2026-10-12_revision-R1-R5.md` | `3632aa6` (2026-10-12) | `c92df73` (R3 method), `f392b74` (R4c design and prediction) |
| `2026-10-14_C8-extra-checks.md` | `90cfc34` (2026-10-14) | `395f8a2`, `e100599` (X3 protocol) |
| `2026-10-17_C10-kaduk-external-set.md` | `eb90ef2` (2026-10-17) | |
| `2026-12-01_J1-open-model-and-external-baseline.md` | `27a137b` (2026-12-01) | |

J1 was timestamped in a restricted Zenodo record, 10.5281/zenodo.24781988 (2026-12-03), with `scripts/56_xtalnet_embed.py`
at `108668b`; the deposit came after the J1a run (2026-12-02/03) and before the J1b run. Its earlier public timestamp is
the push of this commit (then `699cb1f`) on 2026-12-01; the Zenodo record names the file's commits by their IDs
of that time, `699cb1f` and `fab283c`.

Pointers to unpublished files in the R1-R5 file are replaced with `[…]`; nothing else is changed.

The repository history was rewritten on 2026-12-01 and again on 2026-12-04 (old-to-new commit tables:
`docs/history-rewrite-2026-12-01.md`). The earlier histories, with their original commit IDs, are archived with
restricted access at https://doi.org/10.5281/zenodo.24734457 (before 2026-12-01) and
https://doi.org/10.5281/zenodo.24818887 (2026-12-01 to 2026-12-04) and are available to editors and referees on
request.
