# Frozen spec — Item 3: noise reference for RQ2 asymmetry (stage 35)

Frozen 2026-12-02, before any outcome below was computed. Amendments must be appended with a date and must not edit this text.

## Question
Is the directional asymmetry between same-state twins larger than the asymmetry produced by swapping two halves of one plant's own history?

## Placebo asymmetry (per plant p, scheme s ∈ {chrono, interleaved})
- Half models f_A, f_B: the persisted S12_P1 models `artifacts/s12/p1/models/{p}/{s}_A.joblib` and `{s}_B.joblib` (no refit).
- g_AB = MAE(f_A) − MAE(f_B) on p's TEST rows inside the CS4 support built from half A. This is the committed S12_P1 placebo value.
- g_BA = MAE(f_B) − MAE(f_A) on p's TEST rows inside the CS4 support built from half B, with the identical rule (source-half median/IQR scaling, k = 5, q = 0.95 of leave-one-out distances).
- Placebo asymmetry |A_p^s| = |g_AB − g_BA|.

## Observed asymmetry
- Half-history twin asymmetry |A_ij^half| = |OTG_half(i→j) − OTG_half(j→i)| for the within-UF pairs computable in both directions in `S12_P1_OTG_HALF_DIRECTIONAL.csv` (training size matched to the placebo).

## Primary estimands
- **N1**: for each scheme, the number k of within-UF pairs with |A^half| > P95 of the placebo |A_p^s| across plants, against the null expectation 0.05·n_pairs.
- **N2**: the binomial upper tail P(X ≥ k | n_pairs, 0.05), reported as descriptive (pairs share plants and are not independent).

## Secondary (reported)
- S1: the same counts using the primary full-TRAIN |A| (labelled as not training-size matched).
- S2: median placebo |A| per scheme, and median |A^half|.

## Interpretation rules (pre-declared)
- k clearly above the expectation in both schemes: "some pairs are more asymmetric than within-plant noise". Otherwise: "the typical asymmetry is not distinguishable from within-plant noise", with the pairs that exceed named.
- With 13 placebo plants the P95 is close to the placebo maximum; this is stated.

## Validations (gate)
- V1: g_AB reproduces the committed S12_P1 placebo values within 1e-9 for every computable plant and scheme.
- V2: the B-half support uses only half-B TRAIN rows; no TEST row enters any support or scaling.
- V3: half-model files match the SHA-256 recorded by S12_P1 provenance, when recorded.

## Amendment A2 (2026-12-02, before stage 35 was run)
"Clearly above the expectation" is operationalized as: k above 0.05·n_pairs **and** binomial upper tail < 0.05, in both schemes. Placebo |A| uses all primary plants computable in a scheme (not only within-UF plants), as in S12_P1.
