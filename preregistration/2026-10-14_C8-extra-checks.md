   - C8 Frank's three extra checks. Designs + predictions fixed here BEFORE any number (10-14):
     - [ ] X1 bin-averaged Cu grid (sensitivity, pre-declared rule). Each measured pattern goes onto the Cu
           grid by area-preserving bin averaging (the mean of the native pattern over each Cu grid point's
           d-range, as R1 did for ln q) instead of np.interp; behind a flag, interp stays the default. Score
           every classical score + the model with 28 (new tag, ln q v2, no R2 switches) locally; paired macro
           top-1 against the main benchmark. RULE: if any classical score's compound-weighted top-1 moves by
           more than 0.05 (point estimate) in either answer set, propose to Frank that it become primary (GPU
           rescore of hubness/CSLS/library curves, ~$0.5); otherwise it is a sensitivity check (Section 4.6 +
           ESI). PREDICTION: every change within +-0.02; Cu lab patterns barely move.
     - [ ] X2 critic2 zero offset (sensitivity). Per sc pattern an ANSWER-BLIND native zero offset: delta =
           argmax over native shifts (+-0.5 deg x lambda/lambda_Cu, step 0.02 deg x lambda/lambda_Cu) of the
           cosine between the background-subtracted measured pattern, shifted by -delta and put on the Cu grid,
           and the clean rendering of its ln q top-1 entry (never the answer). fit.peaks positions shifted by
           -delta (equivalent to refitting a shifted pattern). Rerun only the 36 shortlists that hold the
           answer (1,800 comparisons; a miss stays a miss) on a rented CPU box (manual mode, CSD CIF upload,
           pull armed at launch, self-stop + watchdog). Report re-rank top-1/top-10 with paired diffs against
           the unshifted re-rank, and the delta distribution. PREDICTION: lab Cu median |delta| <= 0.03 deg;
           re-rank top-1 moves within +-0.05, unresolved.
     - [ ] X3 critic2 refits of the 22 pressure-series patterns. Tune XRPD BACKGROUND/FIT settings using ONLY
           the own-entry positive control as the criterion (never the sc answers); fix one setting for all 22;
           refit; rerun their answer-holding shortlists, the control and the injection (~300 comparisons,
           local). Report the re-rank with refitted pressure-series patterns as a sensitivity. PREDICTION: the
           control improves (own entry first for a majority), the re-rank's sc top-1 rises by <= 0.03 because
           most pressure-series answers are outside the shortlist (injection: 1 of 17 first with old fits).
           TUNING PROTOCOL (fixed 10-14 before any tuning run, after looking at 3 fits): the 20-knot David-Sivia
           background oscillates by +-30,000 counts on pattern_213 (MEHNIY 8.9 GPa), whose cut pattern starts
           with zero-intensity points; critic2's only fit settings are XRPD BACKGROUND nknot (default 20) and
           XRPD FIT ymax_peakdetect (default: median intensity) and nadj (1 or 2, default 2). Every setting
           first drops leading/trailing zero-intensity points. Grid: nknot in {10, 20, 40} x ymax in {default,
           0.02, 0.05 x max of the background-subtracted profile}; nadj 2. Criterion: the lowest median DIFF of
           the 22 patterns against their OWN powder-study entry (no sc answer, no shortlist used); ties -> the
           setting closest to the default. The chosen setting refits all 22; then their full shortlists (1,100
           comparisons, for the control and injection ranks too), controls and injections are rerun with it
           (box session together with X2). Code: scripts/35_critic2_dac.py.
           AMENDMENT (10-14, after a 2-setting test on pattern_213, BEFORE the grid run): the own-entry DIFF
           rewards sparse peak lists (k40_y05: 5 peaks, own DIFF 0.011; k20_ymed after trimming: 51 peaks,
           0.043; original fit 0.227), so the grid criterion would pick degenerate fits, and a criterion that
           measures discrimination would cost ~600-800 more comparisons. The identified defect needs no tuning:
           leading zero-intensity runs (29-44 points) occur in exactly 10 of the 59 patterns, all pressure
           series (EPIVEF 2, LILRIJ 1, MEHNIY 7; NAPHTA, HOJQII and every ambient pattern have none). X3 is now:
           drop the zero-intensity points and refit with critic2's defaults, for every pattern that has them
           (these 10); no grid. Rerun their 10 x 50 shortlist comparisons, controls and injections.
