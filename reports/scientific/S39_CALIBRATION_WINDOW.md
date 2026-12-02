# S39 — Calibration window and Spearman interval

Source: `artifacts/sot.json` → `results.calibration_window`; spec `docs/method_amendments/CALIBRATION_WINDOW_FROZEN_SPEC.md`. 40 same-UF twin directions, 13 targets, full TEST rows; affine map fitted on the first k VALIDATION days.

| k (days) | Calibrated twin OTG [95% CI] | Calibrated − zero-shot twin [95% CI] |
|---|---|---|
| 1 | +0.0103 [−0.0021, 0.0230] | +0.0048 [−0.0043, 0.0152] |
| 3 | +0.0039 [−0.0038, 0.0113] | −0.0016 [−0.0104, 0.0069] |
| 7 | +0.0007 [−0.0065, 0.0074] | −0.0048 [−0.0159, 0.0057] |
| 14 | −0.0025 [−0.0095, 0.0034] | −0.0081 [−0.0191, 0.0019] |
| all (15–83) | −0.0037 [−0.0109, 0.0023] | −0.0093 [−0.0201, 0.0005] |

- k* = none: no tested window significantly improved on the zero-shot twin (pre-declared rule). The point estimates improve monotonically with k; one day of data makes the twin worse on average; the offset map behaves the same way.
- Spearman ρ = 0.916, indicative 95% interval [0.622, 1.000] over 12 donors.
- Consequence for the manuscript: "calibrate as soon as target data exist" is not supported; the data support "calibration helps only with a few weeks of target data, and the gain is not distinguishable from zero here".
