# J1 results (preregistration/2026-12-01_J1-open-model-and-external-baseline.md, 699cb1f; restricted Zenodo timestamp
10.5281/zenodo.24781988, deposited 2026-12-03 after J1a and before J1b)

## J1a. COD-only model `cod_sym_s0`

Training: Anvil gpu-debug, four 30-minute slices resumed from `state.pt` (12-02 and 12-03), 60 epochs, recipe of
`d3_sym_s0` with only the data changed (refcodes/cod/). Best epoch by degraded in-batch validation top-1 = last epoch
(59): 0.705 (`d3_sym_s0` on the CSD split: 0.864). Library structure embeddings: scripts/44_d3_embed.py
`--structures_only --device cpu`.

Primary, measured patterns of the open replica (scripts/28_rescore.py eval, tag main, COD truth; 190 patterns, 123
compounds, 108,902 entries; `rescore_main_cod_cod_sym_s0.json`):

| score | compound-weighted top-1 [95 % CI] | median rank |
|---|---|---|
| model `cod_sym_s0` | 0.041 [0.008, 0.081] | 2,287.5 |
| model `d3_sym_s0` (CSD-trained, Section 4.8) | 0.019 [0.000, 0.043] | 2,576 |
| ln q scan (unchanged) | 0.904 [0.851, 0.951] | 1 |
| Pearson (unchanged) | 0.871 [0.811, 0.923] | 1 |

Single-crystal set of the replica (35 patterns, 9 compounds): `cod_sym_s0` 0.111 [0.000, 0.333] (1 compound),
`d3_sym_s0` 0.000, ln q 0.556.

Prediction (compound-weighted top-1 below 0.10, median rank above 1,000): **met**.

Secondary, simulated patterns of cod_test (10,890 entries; scripts/58_cod_sim_retrieval.py;
`cod_sim_retrieval_test_cod_sym_s0.json`, per-query ranks in the `.ranks.npz`):

| condition | in-batch top-1 (512) | full-library own-entry top-1 | top-10 | median rank |
|---|---|---|---|---|
| clean | 0.832 | 0.194 | 0.574 | 7 |
| degraded (fixed validation draw) | 0.711 | 0.136 | 0.425 | 17 |

Prediction (top-1 above 0.5 on clean simulated patterns): **met for in-batch top-1, not met for full-library top-1**.
The preregistration names both metrics and does not say which one the threshold applies to; both are reported.

Pipeline check: the same script on cod_val (degraded, in-batch) gives 0.7055 against the training log's 0.7049
(structure side from CPU embeddings here, from the GPU forward in training).

## J1b. XtalNet hMOF-400

Library embeddings: Anvil gpu-debug, 2 GPUs per 30-minute slice (scripts/box/anvil_xtalnet.sbatch, 5daa236; five
slices on 12-03), GPU vs CPU parity checked on the first 64 entries of every shard. CSD library 309,080 entries, COD
library 108,902; primitive Niggli cells, median 152 atoms (max 2,208 CSD, 2,728 COD), no conventional-cell fallbacks.
All 26 library files md5-identical after transfer. Queries embedded locally (scripts/56 queries).

Primary, measured patterns (scripts/56 eval, tag main; `xtalnet_rescore_main_{csd,cod}.json`, per-pattern ranks of
XtalNet in the `.ranks.npz`). The random-ordering median is scripts/48's pooled formula (pattern q with m correct
entries among N rankable ones); 'single-crystal' is the full set (CSD: ambient 38/24 + pressure series 22/5).

| library | answer set | queries | patterns / compounds | compound-weighted top-1 [95 % CI] | top-10 | median rank | random-ordering median |
|---|---|---|---|---|---|---|---|
| CSD | any same-form | bkg | 188 / 121 | 0.000 [0.000, 0.000] | 0.000 | 29,595 | 75,586 |
| CSD | any same-form | raw | 188 / 121 | 0.000 [0.000, 0.000] | 0.000 | 39,658 | 75,586 |
| CSD | single-crystal | bkg | 60 / 29 | 0.000 [0.000, 0.000] | 0.000 | 15,244.5 | 106,448 |
| CSD | single-crystal | raw | 60 / 29 | 0.000 [0.000, 0.000] | 0.000 | 18,865 | 106,448 |
| COD | any same-form | bkg | 190 / 123 | 0.000 [0.000, 0.000] | 0.008 | 11,555 | 34,189 |
| COD | any same-form | raw | 190 / 123 | 0.000 [0.000, 0.000] | 0.001 | 15,311.5 | 34,189 |
| COD | single-crystal | bkg | 35 / 9 | 0.000 [0.000, 0.000] | 0.111 | 2,182 | 46,920 |
| COD | single-crystal | raw | 35 / 9 | 0.000 [0.000, 0.000] | 0.000 | 1,642 | 46,920 |

Against our models (paired over compounds, XtalNet bkg minus the CSD model `d3_sym_s0` bkg): CSD benchmark top-1
-0.017 [-0.041, 0.000], top-10 -0.045
[-0.087, -0.017] (121 compounds; the CSD model's median
rank is about 5,600); open replica top-10 -0.037 [-0.077, 0.000]
(123 compounds; median ranks 2,576 for the CSD model and 2,288 for `cod_sym_s0`).

Prediction (compound-weighted top-1 below 0.05 on measured patterns): **met** (0.000 everywhere).

Secondary, clean simulated patterns of cod_test in XtalNet's own input format (scripts/59: primitive Niggli cell ->
pymatgen, Cu K-alpha1, 3-30 deg, augment.CLEAN profile on XtalNet's grid, XtalNet's peak picking;
`xtalnet_cod_sim_retrieval_test.json` + `.ranks.npz`). The degraded draw of scripts/58 is defined on our 5-50 deg grid
and has no XtalNet counterpart, so only the clean (most favourable) condition is run.

| model | in-batch top-1 (512) | full-library own-entry top-1 | top-10 | median rank |
|---|---|---|---|---|
| XtalNet hMOF-400 | 0.015 | 0.000 | 0.001 | 29,653.5 |
| `cod_sym_s0` (J1a) | 0.832 | 0.194 | 0.574 | 7 |

Chance: in-batch 1/512 = 0.002; full-library median rank 54,451.5.

Prediction (below our model on simulated cod_test patterns as well): **met**.
