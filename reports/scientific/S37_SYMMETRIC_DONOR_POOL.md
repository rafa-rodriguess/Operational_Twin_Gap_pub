# S37 — Symmetric non-twin donor pool and donor-specific quality

Source: `artifacts/sot.json` → `results.symmetric_donor_pool`; spec `docs/method_amendments/SYMMETRIC_DONOR_POOL_FROZEN_SPEC.md`. The same 12 non-primary donors (fitted as in S11 R8) are scored on the full TEST rows of all 13 targets.

- **P1** NS − NO′ = +0.0251 [0.0072, 0.0417] over 10 targets: with an identical donor pool, same-UF non-twins are worse donors than other-UF non-twins. Levels: NS 0.0549, NO′ 0.0260.
- **P2** Spearman ρ = 0.916 across 12 donors between mean OTG on other-UF and on same-UF targets: donor quality is largely donor-specific.
- **P3** PS_012 is the 2nd-worst and PS_005 the 4th-worst donor on other-UF targets.
- **P4** No plant crosses the pre-declared 25% near-STC deviation threshold.

Reading
- The stage-36 NS penalty is mostly a property of particular donor plants (P2, P3), and the same-UF penalty persists with the same pool (P1), driven by GO and RJ controls. Being in the same state does not make a non-twin a better donor in this fleet.
- Non-primary donors are weaker on average than primary ones (NO′ 0.0260 vs NO 0.0026 in stage 36), so the selection asymmetry flagged in S36 was real; RQ3's twin advantage partly reflects which plants were available as controls.
- Exploratory, not a spec claim: the three plants with the largest near-STC output deviation (PS_010, PS_012, PS_047; −17% to −18%) are the worst donor, the second-worst donor, and the outlier twin target. Hypothesis for future work: an operational capacity check may screen donors better than the datasheet.
