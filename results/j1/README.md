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

Running (Anvil gpu-debug, scripts/box/anvil_xtalnet.sbatch). Queries embedded locally: 188 CSD-benchmark patterns,
190 open-replica patterns.
