# S36 — Donor ladder: same datasheet or same place? (post-result analysis)

Source: `artifacts/sot.json` → `results.donor_ladder`; spec `docs/method_amendments/DONOR_LADDER_FROZEN_SPEC.md` (frozen before execution, after stages 31–35 were seen). All donors scored zero-shot on the full eligible TEST rows of 13 targets; OTG relative to each target's local model; 95% target-cluster bootstrap.

## Rung levels (mean OTG; positive = worse than local)
| Rung | Meaning | OTG [95% CI] | Targets |
|---|---|---|---|
| POOL | leave-target-out fleet model | −0.0063 [−0.0154, 0.0016] | 13 |
| CAL | same-state twin + affine on target VALIDATION | −0.0037 [−0.0109, 0.0023] | 13 |
| NO | other datasheet, other UF (primary plants) | +0.0026 [−0.0071, 0.0109] | 13 |
| TS | same datasheet, same UF | +0.0055 [−0.0079, 0.0193] | 13 |
| TO | same datasheet, other UF | +0.0165 [0.0022, 0.0290] | 9 |
| NS | other datasheet, same UF (R8 controls) | +0.0549 [0.0342, 0.0745] | 10 |

## Primary contrasts
- L1 TO − TS = +0.0053 [−0.0142, 0.0212]: not distinguishable.
- L2 NS − TS = +0.0546 [0.0386, 0.0696]: same-UF non-twins are worse donors than same-UF twins.
- L3 NS − TO = +0.0518 [0.0462, 0.0569] (G2-GO only, 6 targets).
- L4 POOL − TS = −0.0119 [−0.0229, −0.0032]: the fleet model beats the same-state twin.
- L5 POOL = −0.0063 [−0.0154, 0.0016]: not distinguishable from the local model (row-pooled variant −0.0097 [−0.0183, −0.0019]).

## Secondary contrasts
- NO − TO = −0.0167 [−0.0231, −0.0095]; NO − NS = −0.0490 [−0.0694, −0.0284]; CAL − TS = −0.0093 [−0.0201, 0.0005].
- L2 with the primary matched control only: +0.0375 [0.0216, 0.0513].

## Reading
- The 2×2 does not show a consistent datasheet or place effect: other-datasheet donors from other UFs (NO) are as good as same-state twins, while other-datasheet donors from the same UF (NS) are much worse, driven by the GO controls PS_005 and PS_012.
- NS uses non-primary plants fitted by the R8 procedure; NO uses primary plants. This selection asymmetry is a possible confound and must be disclosed. Exploratory check (not in SoT): the controls' own validation MAE (0.046–0.101) lies in the range of the primary plants' test MAE.
- Robust, actionable results: pooling beats the same-state twin (L4), and calibration brings the twin to the local model's level.
