# Frozen spec — How many target days does calibration need? + Spearman interval (stage 39)

Frozen 2026-12-02, before any outcome below was computed (only the count of VALIDATION days per target was inspected: 15–83). Amendments must be appended with a date and must not edit this text.

## Question
The paper recommends calibrating a borrowed twin model "as soon as target data exist". How many days of target data does that take?

## Units and rows
- The 40 same-UF twin directions of stage 36 (TS donors, 13 targets), scored on full target TEST rows D(j); reference = target's local model.
- Calibration data: the rows of the first k distinct calendar days (UTC date) of the target's VALIDATION period, in chronological order. k ∈ {1, 3, 7, 14} (every target has ≥ 15 VALIDATION days); k = all VALIDATION days reproduces stage-36 CAL.
- Maps fitted by least squares on the calibration rows: affine y ≈ a + b·ŷ (primary, as CAL) and offset y ≈ ŷ + c (secondary).

## Primary estimands (plant-balanced; 95% target-cluster percentile bootstrap, B = 5000, seed 42)
- **C1(k)**: OTG of the affine-calibrated twin, for each k.
- **C2(k)**: C1(k) − TS (paired within target, TS = uncalibrated twin OTG on the same rows).
- **k\***: the smallest k for which the C2(k) interval lies entirely below 0; "none" if no k qualifies.

## Secondary (all reported)
- Offset map: C1(k) and C2(k).
- k = 30 for the targets that have ≥ 30 VALIDATION days (number reported).
- **Spearman interval**: 95% percentile bootstrap over the 12 stage-37 donors (B = 5000, seed 42) of ρ between mean OTG on other-UF and on same-UF targets; labelled indicative because donors share targets.

## Interpretation rules (pre-declared)
- If k\* exists: "k\* days of target data suffice for calibration to improve on the zero-shot twin". If not: "calibration did not significantly improve on the zero-shot twin at any tested window".
- C1(k) intervals containing 0 are described as "not distinguishable from the local model", never as "equal".

## Validations (gate)
- V1: k = all reproduces stage-36 CAL OTG per direction within 1e-12.
- V2: calibration rows are VALIDATION rows only and all precede every TEST row of the target.
- V3: the Spearman point estimate reproduces stage 37 (0.916) within 1e-12.
- V4: 40 directions, 13 targets for every k ≤ 14.
