# Frozen spec — Donor ladder: same datasheet or same place? (stage 36)

Frozen 2026-12-02, after stages 31–35 were seen and before any outcome below was computed. This is a **post-result, added analysis** motivated by those results (reframing approved by Rafa); RQ1–RQ3 keep their original definitions and values. Amendments must be appended with a date and must not edit this text.

## Question
For zero-shot expected-power modelling of a target plant, how do donor models rank when they share the target's datasheet, its federative unit (UF), both, or neither, and how do they compare with a leave-target-out fleet model and with a recalibrated twin?

## Targets and rows
- Targets: the 13 primary plants with at least one same-UF twin.
- Rows D(j): every eligible TEST row of target j (as stage 34; no support restriction, so every donor is scored on identical rows).
- Reference: target's local SplineRidge model f_j. For donor d, OTG(d→j) = MAE(d, D(j)) − MAE(f_j, D(j)).

## Rungs (donor sets per target; rung value = mean OTG over the donors in the set)
- **TS** twin, same UF: same technical key, same UF (all such donors, PS_048 included).
- **TO** twin, other UF: same key, different UF (S04 models; exists only for G2 targets).
- **NS** non-twin, same UF: every same-UF non-twin that is `ELIGIBLE_STRUCTURALLY_EXECUTABLE` in `S11_A2_R8_ELIGIBILITY.csv`, fitted exactly as in S11 R8 (own chronological split, `SPLINE_GRID`, selection on own VALIDATION MAE).
- **NO** non-twin, other UF: primary plants (S04 models) with a different key and a different UF.
- **POOL**: the persisted leave-target-out pooled model, plant-balanced variant (`artifacts/s12/p8/models/plant_balanced/{j}.joblib`).
- **CAL**: TS donors after an affine map y ≈ a + b·ŷ fitted by least squares on **all** target VALIDATION rows (no support restriction).

## Primary estimands (paired within target, then plant-balanced; 95% target-cluster percentile bootstrap, B = 5000, seed 42)
- **L1 place, same datasheet**: TO − TS, targets with both.
- **L2 datasheet, same place**: NS − TS, targets with both.
- **L3 datasheet vs. place**: NS − TO, targets with both (expected: G2-GO only). Positive means the same-datasheet donor from another UF beats the same-UF donor with another datasheet.
- **L4 pool vs. twin**: POOL − TS, all 13 targets.
- **L5 pool vs. local**: POOL OTG, all 13 targets.

## Secondary (all reported)
- Rung levels (OTG of TS, TO, NS, NO, POOL, CAL, and offset-only CAL) with their target counts.
- NO − TO, NO − NS, CAL − TS.
- Descriptive ordering of all rungs on the targets where every rung exists.
- L2 with only the primary matched control (as in RQ3); L4/L5 with the row-pooled variant.

## Interpretation rules (pre-declared)
- A contrast is called a difference only if its interval excludes 0; otherwise "not distinguishable". No ranking is asserted beyond the contrasts.
- L3 rests on one group in one UF; any statement is scoped to G2-GO.
- Positive OTG means worse than the local model; L5 below 0 with an interval excluding 0 means the pooled model beats the local model on full rows.

## Validations (gate)
- V1: local MAE on D(j) equals the committed `S04_LOCAL_METRICS.csv` test MAE within 1e-9.
- V2: TS OTG per direction equals stage 34 `otg_full` within 1e-12.
- V3: refitted NS models reproduce the committed R8 `control_otg_common_rows` within 1e-9 on every computable same-UF cell with a same-UF twin source.
- V4: pooled models reproduce committed `S12_P8_DIRECTIONAL.csv` `otg_pool_bal` on the supported rows of the 35 within-UF directions within 1e-9.
- V5: no donor equals its target; pooled leakage flags in the SoT are false.
