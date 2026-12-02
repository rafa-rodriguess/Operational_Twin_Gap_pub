# Frozen spec — Daily-aggregated monitoring consequence (stage 38)

Frozen 2026-12-02, before any outcome below was computed. Amendments must be appended with a date and must not edit this text.

## Question
Stage 33's row-level monitor was too coarse to compare detection. With daily aggregation, does zero-shot twin reuse change false alarms or the detection of injected derates?

## Units and rows
- The 35 computable within-UF directions (SplineRidge, CS4), rows D(j|i) as in stage 33 (same-row protocol).
- A day enters when it has at least 8 rows (2 h of POA > 50 W/m²) in the evaluated set; the same rule applies to calibration days.

## Monitor (fixed a priori)
- Daily relative shortfall r_d = Σ(ŷ − y) / Σŷ over the day's rows.
- A day alarms when r_d > q_m, with q_m the 95th percentile (linear) of r_d over the model's calibration days:
  - transferred f_i: plant i VALIDATION days (zero-shot);
  - local f_j: plant j VALIDATION days.
- Injection: y′ = (1 − d)·y on every row of every evaluated day.

## Primary estimands
- **D1 ΔFAR** = FAR(f_i) − FAR(f_j), share of alarming days without injection.
- **D2 ΔTPR₅** = TPR(f_i) − TPR(f_j) at d = 5%.
- **D3 monitor sensitivity**: TPR₅ of the local model (level), to show whether detection is measurable at all.
- Aggregation as RQ1: mean over sources within target, then across 13 targets; 95% target-cluster percentile bootstrap, B = 5000, seed 42.

## Secondary (all reported)
- ΔTPR and TPR levels at d = 3% and 10%; D1–D2 with q at the 99th percentile; target-calibrated threshold for f_i (its daily shortfalls on target j VALIDATION days); number of directions with ΔFAR > 0.10 or ΔTPR₅ < −0.10.

## Interpretation rules (pre-declared)
- D3 below 0.5: "daily monitor still too coarse to compare detection at 5%"; D2 is then reported but not interpreted.
- Otherwise D1/D2 intervals entirely above/below 0 are called increases/decreases; else "no fleet-level change detected".

## Validations (gate)
- V1: row-level OTG reconstructed from S06 predictions equals the committed S06 values within 1e-9.
- V2: calibration days use VALIDATION rows only.
- V3: with d = 0, TPR equals FAR for both models.
- V4: 35 directions, 13 targets; every direction has at least one evaluated day.
