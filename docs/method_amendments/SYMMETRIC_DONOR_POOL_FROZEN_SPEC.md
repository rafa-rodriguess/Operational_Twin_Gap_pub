# Frozen spec — Symmetric non-twin donor pool and donor-specific quality (stage 37)

Frozen 2026-12-02, before any outcome below was computed. Amendments must be appended with a date and must not edit this text.

## Question
In stage 36, same-UF non-twin donors (non-primary R8 controls) were much worse than other-UF non-twin donors (primary plants). Is that a place effect, or a property of the specific donor plants?

## Donors, targets, rows
- Donors: the 12 non-primary control plants that appear as `ELIGIBLE_STRUCTURALLY_EXECUTABLE` same-UF non-twins in `S11_A2_R8_ELIGIBILITY.csv` (PS_001, 005, 007, 008, 009, 010, 011, 012, 013, 036, 037, 038), each fitted exactly as in S11 R8 / stage 36.
- Targets: the 13 stage-36 targets. Rows: full eligible TEST rows D(j). OTG(c→j) = MAE(c, D(j)) − MAE(f_j, D(j)).
- Classes per target: **NS** = donors in the target's UF; **NO′** = donors in other UFs. Same donor pool, same fitting, so the classes differ only in place.

## Primary estimands
- **P1 place effect among non-twins:** NS − NO′ (mean over donors within class, paired within target, plant-balanced across targets with both classes), 95% target-cluster percentile bootstrap (B = 5000, seed 42).
- **P2 donor consistency:** Spearman ρ across the 12 donors between each donor's mean OTG on other-UF targets and on same-UF targets (descriptive).
- **P3 GO controls:** mean OTG of PS_005 and PS_012 on other-UF targets, and their rank among the 12 donors (1 = worst).

## Secondary (descriptive)
- **P4 normalization check**, for the 12 donors and the 14 primary plants, on TRAIN rows: median y_dc_normalized when POA is in [900, 1100] W/m², and the 99th percentile of y_dc_normalized. A plant is flagged when its near-STC median deviates by more than 25% from the median over all 26 plants (threshold fixed here).
- Donor × target OTG matrix (12 × 13).

## Interpretation rules (pre-declared)
- P1 interval includes 0: "no place effect among non-twins once the donor pool is the same". Interval above 0: "same-UF non-twins are worse donors even with the same pool". Below 0: "same-UF non-twins are better".
- P2 ρ ≥ 0.5 is described as "donor quality is largely donor-specific"; otherwise "not consistent across target sets".
- If PS_005 or PS_012 is flagged in P4, the stage-36 NS penalty is described as plausibly linked to those plants' normalization (a hypothesis, not proof).

## Validations (gate)
- V1: refitted donors reproduce the committed R8 `control_otg_common_rows` within 1e-9 (as stage 36 V3).
- V2: local MAE on D(j) equals the committed `S04_LOCAL_METRICS.csv` test MAE within 1e-9.
- V3: OTG for every (target, donor) pair also scored in stage 36 equals `S36_DONOR_ROWS.csv` within 1e-12.
- V4: no donor is a target or shares a target's technical key.
