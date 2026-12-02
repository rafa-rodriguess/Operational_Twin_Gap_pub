# S33–S35 — Strengthening results (items 1–3)

All values come from `artifacts/sot.json` (`results.otg_monitoring`, `results.otg_full_row`, `results.rq2_null`). Specs: `docs/method_amendments/*_FROZEN_SPEC.md`, frozen before execution (commit f6ede76). Intervals: 95% target-cluster percentile bootstrap, B = 5000, seed 42. No model was refit.

## Item 1 — Monitoring consequence (stage 33)
- M1 ΔFAR (q99) = 0.0017 [−0.0011, 0.0048]; FAR transfer 0.0095, local 0.0078.
- M2 ΔTPR at 5% derate (q99) = 0.0015 [−0.0011, 0.0042]; TPR₅ transfer 0.0107, local 0.0093.
- Spec verdict for both: **no fleet-level change detected**. S5 tail: no direction has ΔFAR > 0.05 or ΔTPR₅ < −0.05.
- Secondary: q95 ΔFAR 0.0102 [−0.0068, 0.0307], ΔTPR₅ 0.0149 [−0.0128, 0.0501]; alarm disagreement 0.0046 [0.0026, 0.0068]; target-calibrated thresholds ΔFAR 0.0003, ΔTPR₅ −0.0003.
- **Caveat that limits the result:** row-level q99 thresholds are large (median 0.336 normalized DC in `artifacts/s33_otg_monitoring/S33_DIRECTIONAL.csv`, not in the SoT; driven by heavy-tailed VALIDATION shortfalls), so TPR under 3–10% derates stays close to FAR for both models. The monitor itself barely detects such derates, so "no change in detection" is weak evidence. The false-alarm contrast is the more informative half.

## Item 2 — OTG without the support restriction (stage 34)
- F1 RQ1_full = 0.0067 [−0.0067, 0.0204], vs. 0.0049 [−0.0063, 0.0167] on supported rows (median unsupported share 0.434).
- F2 RQ2_full = 0.0386 (15 pairs), vs. 0.0295.
- F3 RQ1 on unsupported rows only = 0.0073 [−0.0113, 0.0264] (35 directions).
- Secondary: 40 directions including PS_048 sources 0.0055; relative OTG on full rows median 0.0742, p75 0.2784; HGB RQ1_full 0.0074.
- Spec verdict: intervals overlap → **restricted and full-row estimates are compatible**. Point estimates rise by about 40% and the relative tail gets heavier, consistent with the "lower bound" reading but not a material understatement.

## Item 3 — Noise reference for RQ2 (stage 35)
- Placebo |A| P95 over 13 plants: 0.0538 (chronological), 0.0587 (interleaved).
- k = 2 of 15 within-UF pairs exceed it in both schemes (PS_045/PS_047, PS_046/PS_047; both MS), vs. 0.75 expected; binomial tail 0.171.
- Spec verdict (A2): **typical asymmetry not distinguishable from within-plant noise**; the MS pairs involving PS_047 exceed it.
- Secondary: median twin |A| (half-history) 0.0222 vs. placebo medians 0.0105 / 0.0062; full-TRAIN |A| gives the same k = 2.
