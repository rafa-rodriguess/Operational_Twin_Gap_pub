# Frozen spec — Item 2: OTG without the support restriction (stage 34)

Frozen 2026-12-02, before any outcome below was computed. Amendments must be appended with a date and must not edit this text.

## Question
How much reuse cost does the support restriction leave out?

## Units and rows
- The same 35 computable within-UF directions as RQ1 (SplineRidge, CS4 defines the split between supported and unsupported rows).
- Full rows D(j): every eligible TEST row of target j (`S04_LOCAL_TEST_PREDICTIONS.parquet`, SplineRidge).
- Unsupported rows D(j|¬i) = D(j) \ D(j|i).
- Transferred predictions: source full model `artifacts/s04/models/{i}/SplineRidge/full.joblib` on the six core features from the panel; local predictions from `S04_LOCAL_TEST_PREDICTIONS.parquet`.

## Primary estimands
- **F1 RQ1_full**: OTG of Eq. (2) on D(j), plant-balanced as RQ1, 95% target-cluster bootstrap (B = 5000, seed 42).
- **F2 RQ2_full**: plant-balanced mean |A| on D(j), over the pairs computable in both directions.
- **F3 RQ1_out**: OTG on D(j|¬i), plant-balanced over directions with at least 30 unsupported rows; number of directions reported.

## Secondary estimands (all reported)
- S1: the 5 PS_048-source directions, which have no CS4 support but can be scored on D(j): RQ1_full over all 40 directions.
- S2: relative OTG on D(j) (median and 75th percentile).
- S3: HGB, F1 only.

## Interpretation rules (pre-declared)
- Report RQ1_full − RQ1 and RQ1_out. If F1's interval lies above the primary point estimate's interval, say the restriction materially understates deployment cost; otherwise say the restricted and full-row estimates are compatible. The "lower bound" sentence in the manuscript is kept, corrected, or removed accordingly.

## Validations (gate)
- V1: restricted to D(j|i), transferred and local MAE equal the committed `S06_TRANSFER_METRICS.csv` within 1e-9.
- V2: local MAE on D(j) equals the committed `S04_LOCAL_METRICS.csv` test MAE within 1e-9.
- V3: |D(j)| equals `n_eligible_target_test` in `S06_TRANSFER_STATUS.csv`.
