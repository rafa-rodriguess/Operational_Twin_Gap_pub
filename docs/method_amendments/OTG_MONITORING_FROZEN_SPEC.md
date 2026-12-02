# Frozen spec — Item 1: monitoring consequence of zero-shot twin reuse (stage 33)

Frozen 2026-12-02, before any outcome below was computed. Amendments must be appended with a date and must not edit this text.

## Question
Does replacing a target's local expected-power model with a same-state twin's model change what a residual-based underperformance monitor reports?

## Units and rows
- The 35 computable within-UF directions (`artifacts/s31_same_state_twins/S31_DIRECTIONAL_SAME_STATE.csv`, `computable=True`), primary family SplineRidge, rule CS4.
- Evaluation rows: the supported target TEST rows of each direction, D(j|i), as in `S06_CROSS_PLANT_PREDICTIONS.parquet`.

## Monitor (fixed a priori)
- Shortfall s = ŷ − y in normalized DC (positive when output is below expectation).
- A row alarms when s > q_m.
- q_m is the 99th percentile (linear interpolation) of s on the VALIDATION predictions of model m on its **own** plant (selected model, `S04_VALIDATION_PREDICTIONS.parquet`):
  - transferred model f_i: plant i VALIDATION (zero-shot: the operator has no target data);
  - local model f_j: plant j VALIDATION.

## Primary estimands
- **M1 ΔFAR** = FAR(f_i) − FAR(f_j) on unperturbed D(j|i), where FAR is the share of alarming rows.
- **M2 ΔTPR₅** = TPR(f_i) − TPR(f_j) after injecting a 5% derate, y′ = 0.95·y, on every row of D(j|i); TPR is the share of alarming rows.
- Aggregation as RQ1: mean over the sources of each target, then mean across the 13 targets; 95% target-cluster percentile bootstrap, B = 5000, seed 42.

## Secondary estimands (all reported)
- S1: ΔTPR at derates 3% and 10%.
- S2: M1–M2 with q at the 95th percentile.
- S3: alarm disagreement, the share of unperturbed rows on which exactly one of the two models alarms.
- S4: target-calibrated transfer: q for f_i taken from f_i's predictions on target j VALIDATION (the "calibrate when target data exist" scenario); M1 and M2 recomputed.
- S5: number of directions with FAR(f_i) − FAR(f_j) > 0.05 and with TPR₅(f_i) − TPR₅(f_j) < −0.05.

## Interpretation rules (pre-declared)
- M1 interval entirely above 0: "zero-shot reuse raises false alarms at fleet level". Entirely below 0: "lowers". Otherwise: "no fleet-level change detected", and S5 is used to describe the tail.
- Same logic for M2 with "detects more / fewer injected derates".
- FAR is an alarm rate on observed data, not a verified false-alarm rate: real faults in TEST would affect both models on the same rows, so only the contrast is interpreted.

## Validations (gate)
- V1: OTG of each direction recomputed from row predictions equals the committed `S06_TRANSFER_METRICS.csv` value within 1e-9.
- V2: every row used for a threshold has split = validation in `S04_ANALYTIC_INDEX.parquet`; no TEST row enters any threshold.
- V3: with zero derate, TPR equals FAR for both models.
- V4: all rates in [0, 1]; 35 directions and 13 targets.
