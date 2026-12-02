# J1. An openly trained model and an external learned baseline (written 2026-12-01, before either run)

Context: JCIM's machine-learning editorial (Wei, Zhu and Merz 2022, doi:10.1021/acs.jcim.2c01031) asks for comparison
with publicly available models and for models that others can run. The CSD-trained checkpoints cannot be released (CSD
licence), and the benchmark compares the learned model only with classical scores. J1 adds two runs.

## J1a. COD-only model (the open replica's own model)

- Data: the 108,902 COD library entries of the open replica (Section 2.6), sticks and symmetry operators unchanged
  (cod/sticks, cod/sticks_symops; md5 identical on the training host).
- Split (scripts/57_cod_split.py, seed 0): entries grouped by sum formula (COD CIFs carry no SMILES, so the Murcko-scaffold
  grouping of the CSD split is not available), groups assigned 80/10/10 by the CSD split's greedy rule:
  87,121 / 10,891 / 10,890. Polymorph families for the hard-negative sampler: formula groups with at least two forms,
  where two entries are one form if their clean patterns correlate at >= 0.99 (the CSD rule) or their primitive reduced
  cells fall within the COD same-form window (volume 6 %, sorted lengths 5 %), which keeps temperature series from being
  each other's negatives: 14,728 families / 59,307 structures. As in the CSD split, the measured patterns' answers are not
  held out (744 same-form answer entries in train, 24 in val, 30 in test; 159 of 196 patterns have one in train).
- Recipe: identical to the reported CSD model d3_sym_s0 (operator tokens, measurement effects, degraded-validation
  checkpoint choice, 60 epochs, batch 512, AdamW 3e-4, weight decay 0.05, 3 warm-up epochs, seed 0). Only the data change.
- Evaluation, fixed now: the open replica's 190 scored patterns of 123 compounds against the 108,902 COD entries, with
  the scoring and truth of Section 4.8 (any same-form entry counts; compound-weighted top-1 with the bootstrap CI;
  median rank), the classical scores unchanged. Secondary: in-batch and full-library top-1 for clean and degraded
  simulated patterns of cod_test.
- Prediction: the COD model behaves like the CSD model on measured patterns: compound-weighted top-1 below 0.10 with a
  median rank above 1,000, while its simulated cod_test retrieval is high (top-1 above 0.5 on clean simulated patterns).
  If the COD model instead reaches the classical scores' range on measured patterns, the CSD model's failure is specific
  to that model or its data, and the paper's discussion of why the model fails must change accordingly.
- Release (with Frank's approval): checkpoint, split files, training log, under CC BY 4.0 (COD data are CC0).

## J1b. XtalNet's public contrastive model as an external learned baseline

- Model: the published XtalNet CPCP checkpoint (Zenodo 13629658; Adv. Sci. 2025), used as released, without
  retraining. It was trained on hypothetical MOFs, so this tests a public model out of its domain; that is stated.
- Input conversion (scripts/56_xtalnet_embed.py): every choice made before scoring and recorded in the script docstring.
- Evaluation: the same queries, libraries, truth and metrics as the learned model, on both the CSD benchmark and the COD
  replica. No tuning on the benchmark; the only free choices are input-format conversions forced by the model's interface.
- Prediction: XtalNet as released ranks the answer first for none or almost none of the compounds (compound-weighted
  top-1 below 0.05) on measured patterns, below our model on simulated cod_test patterns as well, because of the domain
  gap. A higher score would make it the strongest learned model in the paper and would be reported as such.
