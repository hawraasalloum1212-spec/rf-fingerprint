# Locked test: post-hoc analysis (exploratory)

Written after the locked test (`lockbox/ACCESS_LOG.md`), from the committed result files only, by `analysis/analyze_lockbox.py`. No packet was read again and the pre-registered choice (`crnn_plda`) is **not** changed by anything below. All p values are exploratory. Values are percent, mean ± sample sd (ddof = 1) over 5 folds, one packet unless stated.

**Caveat for every locked-test number.** The 11 never-seen transmitters and the 16 locked receivers are the same in every fold; only the 15 ManyTx claimed devices change. Fold spreads and fold t tests therefore understate the uncertainty about *new hardware* (effectively n = 11 devices). Per-trial scores of the locked test were not saved, so a device bootstrap of the subsets cannot be computed from the committed files.

## A. What changed between development and the locked test

TAR@1%FAR uses the threshold that gives exactly 1 % FAR on the tested impostors (an oracle threshold, comparable across settings). 'At the calibrated threshold' uses the threshold the system actually sets from known-device impostors before testing; that is what a user experiences.

| system | dev EER | locked EER | dev TAR@1%FAR | locked TAR@1%FAR | change TAR (points) | locked TAR at calibrated thr. | locked FAR at calibrated thr. |
|---|---|---|---|---|---|---|---|
| crnn_plda | 4.43 ± 0.70 | 7.01 ± 0.25 | 87.36 ± 4.89 | 55.52 ± 7.09 | -31.8 | 74.25 ± 6.91 | 1.89 ± 0.35 |
| crnn_cos | 5.31 ± 0.37 | 7.18 ± 0.32 | 81.81 ± 5.03 | 66.70 ± 3.42 | -15.1 | 75.05 ± 3.16 | 1.81 ± 0.24 |
| fusion_cos | 5.00 ± 0.29 | 6.36 ± 0.30 | 81.85 ± 5.00 | 65.99 ± 3.49 | -15.9 | 76.45 ± 3.28 | 1.96 ± 0.45 |
| fusion_plda | 4.23 ± 0.60 | 6.31 ± 0.33 | 87.75 ± 6.05 | 59.35 ± 5.86 | -28.4 | 72.66 ± 5.36 | 1.72 ± 0.37 |
| spec_plda | 5.22 ± 0.61 | 7.44 ± 0.66 | 76.72 ± 8.22 | 55.50 ± 1.84 | -21.2 | 61.04 ± 3.77 | 1.42 ± 0.48 |
| spec_cos | 5.89 ± 0.31 | 7.46 ± 0.52 | 66.09 ± 6.40 | 44.80 ± 8.60 | -21.3 | 58.51 ± 5.37 | 1.73 ± 0.52 |
| lda_cos | 9.79 ± 2.44 | 12.81 ± 1.55 | 69.91 ± 8.72 | 46.32 ± 4.22 | -23.6 | 49.06 ± 6.49 | 1.09 ± 0.27 |
| nonml | 13.82 ± 1.39 | 15.88 ± 1.27 | 18.89 ± 2.85 | 18.04 ± 3.17 | -0.9 | 19.48 ± 4.16 | 1.15 ± 0.11 |
| oracle_cos | 13.17 ± 1.18 | 14.50 ± 1.20 | 42.71 ± 8.88 | 23.33 ± 3.28 | -19.4 | 33.57 ± 5.07 | 1.48 ± 0.27 |

For `crnn_plda` the EER rose by 2.58 points (inside the H4 band), but the share of genuine packets accepted at 1 % FAR fell by 31.8 points. EER alone hid this. The largest TAR losses of the 9 systems are `crnn_plda` (-31.8 points) and `fusion_plda` (-28.4 points). On the spectrum network PLDA does not stand out: `spec_plda` -21.2 against `spec_cos` -21.3 points. Sections B and C locate and explain the loss.

At the threshold the system actually sets, `crnn_plda` accepts 74.2 % of genuine packets but lets through 1.89 % of impostors instead of the promised 1 %: the calibrated threshold is too loose at new receivers, which makes the TAR look better than the oracle 1 % figure.

## B. Where the loss comes from: never-seen transmitters vs ManyTx devices

Both groups are claimed devices the networks never trained on. 'ManyTx' devices come from the same collection as the development data; 'new transmitters' are the 11 radios outside ManyTx that nobody ever looked at (`PREREGISTRATION.md`, locked test). Subset TAR uses the subset's own impostors.

| system | packets | TAR@1%FAR new tx (n = 11) | TAR@1%FAR ManyTx (n = 15/fold) | EER new tx | EER ManyTx |
|---|---|---|---|---|---|
| crnn_plda | 1 | 13.12 ± 5.07 | 81.22 ± 6.16 | 11.16 ± 0.99 | 5.27 ± 0.68 |
| crnn_plda | 4 | 7.93 ± 2.34 | 80.23 ± 8.23 | 12.22 ± 0.98 | 4.33 ± 1.17 |
| crnn_cos | 1 | 38.44 ± 4.72 | 77.81 ± 5.88 | 10.06 ± 1.17 | 5.94 ± 0.74 |
| crnn_cos | 4 | 24.18 ± 6.04 | 83.16 ± 7.39 | 9.18 ± 1.34 | 4.16 ± 0.71 |
| fusion_cos | 1 | 40.66 ± 6.14 | 79.20 ± 6.37 | 9.14 ± 1.38 | 5.47 ± 0.68 |
| fusion_cos | 4 | 19.98 ± 7.38 | 83.35 ± 8.41 | 8.61 ± 1.48 | 3.91 ± 0.67 |
| fusion_plda | 1 | 22.09 ± 4.71 | 81.22 ± 6.65 | 10.33 ± 0.85 | 4.86 ± 0.72 |
| fusion_plda | 4 | 12.73 ± 4.48 | 78.72 ± 11.32 | 11.51 ± 1.21 | 4.15 ± 1.10 |
| spec_plda | 1 | 34.62 ± 4.73 | 68.96 ± 6.86 | 11.44 ± 0.45 | 6.16 ± 0.88 |
| spec_plda | 4 | 19.80 ± 3.10 | 66.99 ± 14.03 | 12.17 ± 0.94 | 4.82 ± 1.04 |
| spec_cos | 1 | 23.94 ± 9.19 | 59.12 ± 10.65 | 9.81 ± 0.89 | 6.71 ± 0.56 |
| spec_cos | 4 | 10.12 ± 3.55 | 66.87 ± 9.25 | 8.57 ± 1.14 | 4.97 ± 0.76 |
| lda_cos | 1 | 14.00 ± 4.92 | 62.06 ± 3.47 | 19.98 ± 2.27 | 9.79 ± 2.83 |
| lda_cos | 4 | 8.90 ± 2.59 | 63.20 ± 6.46 | 17.72 ± 2.66 | 7.91 ± 3.22 |
| nonml | 1 | 17.95 ± 7.11 | 19.16 ± 4.63 | 16.84 ± 0.95 | 15.29 ± 1.74 |
| nonml | 4 | 13.06 ± 4.17 | 22.21 ± 6.69 | 11.01 ± 1.64 | 13.33 ± 1.78 |
| oracle_cos | 1 | 4.88 ± 2.11 | 37.65 ± 1.14 | 14.79 ± 2.17 | 14.19 ± 1.57 |
| oracle_cos | 4 | 5.18 ± 1.51 | 49.82 ± 2.60 | 10.37 ± 1.46 | 10.12 ± 1.55 |

Genuine trials per fold: new tx 2760–2800, ManyTx 7080–8240. For `crnn_plda`, ManyTx devices at new receivers keep 81.2 % TAR (development: 87.4 %), while the new transmitters fall to 13.1 %. **New receivers cost a few points; new hardware is where the system breaks.**

## C. Rival explanations for the new-transmitter collapse

Two explanations predict different patterns:

* **(i) The networks do not separate unfamiliar hardware.** Then every back-end on the same embeddings should lose about equally on new transmitters, and cosine and PLDA should stay close.
* **(ii) The PLDA layer does not transfer.** PLDA learns which embedding directions vary *within* a device and which separate devices, from the training devices only. If new hardware varies along directions PLDA learned to treat as identity, PLDA should be worse than plain cosine on the same embeddings, on new transmitters specifically, and for every backbone; on ManyTx devices PLDA should still help.

Test: PLDA minus cosine on identical embeddings and trials, per backbone and subset (TAR in points, positive = PLDA accepts more genuine packets).

| backbone | packets | subset | PLDA − cosine TAR@1%FAR | folds PLDA worse | p | PLDA − cosine EER | folds PLDA worse (EER) |
|---|---|---|---|---|---|---|---|
| crnn | 1 | new_tx | -25.3 ± 4.0 | 5/5 | 0.000 | +1.10 | 5/5 |
| crnn | 1 | manytx | +3.4 ± 1.5 | 0/5 | 0.007 | -0.68 | 0/5 |
| crnn | 4 | new_tx | -16.2 ± 4.7 | 5/5 | 0.002 | +3.04 | 5/5 |
| crnn | 4 | manytx | -2.9 ± 6.2 | 2/5 | 0.348 | +0.17 | 3/5 |
| spec | 1 | new_tx | +10.7 ± 6.5 | 0/5 | 0.021 | +1.62 | 5/5 |
| spec | 1 | manytx | +9.8 ± 10.1 | 1/5 | 0.094 | -0.55 | 1/5 |
| spec | 4 | new_tx | +9.7 ± 4.1 | 0/5 | 0.006 | +3.60 | 5/5 |
| spec | 4 | manytx | +0.1 ± 10.5 | 2/5 | 0.981 | -0.15 | 1/5 |
| fusion | 1 | new_tx | -18.6 ± 1.7 | 5/5 | 0.000 | +1.19 | 5/5 |
| fusion | 1 | manytx | +2.0 ± 3.6 | 2/5 | 0.276 | -0.62 | 0/5 |
| fusion | 4 | new_tx | -7.2 ± 6.1 | 5/5 | 0.056 | +2.91 | 5/5 |
| fusion | 4 | manytx | -4.6 ± 12.2 | 2/5 | 0.445 | +0.23 | 3/5 |

Development, same comparison (all claimed devices are unseen ManyTx devices):

| backbone | packets | PLDA − cosine TAR@1%FAR (dev) | folds PLDA worse | p |
|---|---|---|---|---|
| crnn | 1 | +5.5 ± 1.9 | 0/5 | 0.003 |
| crnn | 4 | +3.2 ± 1.1 | 0/5 | 0.003 |
| spec | 1 | +10.6 ± 5.9 | 0/5 | 0.016 |
| spec | 4 | +9.7 ± 7.5 | 1/5 | 0.045 |
| fusion | 1 | +5.9 ± 3.1 | 0/5 | 0.014 |
| fusion | 4 | +3.9 ± 3.7 | 0/5 | 0.074 |

Reading (filled from the numbers above, see `interpretation` in the JSON):

One packet, PLDA − cosine TAR on new transmitters: crnn -25.3, spec +10.7, fusion -18.6; on ManyTx devices at the same receivers: crnn +3.4, spec +9.8, fusion +2.0; in development: crnn +5.5, spec +10.6, fusion +5.9.

**Both explanations hold, in sequence.**

1. *(i) is real.* With plain cosine scoring, which learns nothing from the training devices beyond the network itself, the new transmitters already lose about half their TAR against ManyTx devices at the same receivers (crnn_cos 38.4 vs 77.8; fusion_cos 40.7 vs 79.2). The embeddings separate unfamiliar hardware less well.
2. *(ii) is also real, and it is what made the chosen system fail.* On the EER, PLDA is worse than cosine on new transmitters in 5/5 folds for **every** backbone (+1.1 to +3.6 points), while on ManyTx devices at the same receivers it is better or level, as in development (where PLDA helped every backbone in at least 4/5 folds). So the PLDA layer itself does not transfer to new hardware. The damage at 1 % FAR is largest on the CRNN embeddings (crnn 38.4 → 13.1, −25 points, 5/5 folds); on spectrum embeddings PLDA still raises TAR at 1 % FAR while worsening the EER, so the size of the PLDA penalty depends on the embedding.
3. The selection rule could not see this: development had no never-seen hardware, so PLDA's gain there was real but specific to the ManyTx population. The pre-registered H4 check used EER only, which moved 2.6 points, while TAR at 1 % FAR fell 31.8 points.

What this does not establish: the 11 new transmitters are one set of radios from one capture campaign (see the caveat at the top), so the size of the PLDA penalty is uncertain; the direction is consistent over folds and backbones.

## D. The rejected alternative: fusion_cos against the selected crnn_plda

`fusion_cos` passed the security bar in development (strongest copy accepted 26.4 % < 30 %) and lost on EER, so the pre-registered rule chose `crnn_plda`. Same trials, paired by fold; negative = fusion_cos lower.

| setting | metric | packets | fusion_cos − crnn_plda | folds fusion_cos better | p |
|---|---|---|---|---|---|
| development | main EER | 1 | +0.57 | 0/5 | 0.098 |
| development | TAR@1%FAR | 1 | -5.50 | 0/5 | 0.040 |
| locked | EER | 1 | -0.65 | 5/5 | 0.003 |
| locked | TAR@1%FAR | 1 | +10.46 | 5/5 | 0.007 |
| locked, new tx | TAR@1%FAR | 1 | +27.54 | 5/5 | 0.000 |
| locked, ManyTx | TAR@1%FAR | 1 | -2.02 | 2/5 | 0.375 |
| locked | FAR at dev. threshold | 1 | -1.46 | 5/5 | 0.003 |
| locked | EER | 4 | -1.33 | 5/5 | 0.010 |
| locked | TAR@1%FAR | 4 | +20.57 | 5/5 | 0.003 |
| locked, new tx | TAR@1%FAR | 4 | +12.05 | 5/5 | 0.011 |
| locked, ManyTx | TAR@1%FAR | 4 | +3.13 | 2/5 | 0.419 |
| locked | FAR at dev. threshold | 4 | -1.88 | 5/5 | 0.003 |

*The two "FAR at dev. threshold" rows are indicative only.* For a fusion system this is not a pure development threshold. At the locked receivers, `evaluate()` re-standardises each family's scores with the locked test's own calibration impostors before averaging them, and the development threshold is then applied to those re-standardised scores. `crnn_plda` gets no such step (one family, raw scores). Part of `fusion_cos`'s advantage in these two rows is therefore a label-free recalibration that the single-family system does not receive. The other rows of this table are unaffected (`docs/known_issues.md`).

Strongest spectrum copy accepted on the locked test: `crnn_plda` 12.56 ± 2.11 (development 20.30). **`fusion_cos` was not attacked on the locked test** (only the primary system was), so its security on new hardware is unknown; in development it accepted 26.4 ± 8.0 % of the strongest copies, the highest of the eligible systems and close to the 30 % bar. The selection is therefore not revised: doing so on the locked test would be selection on the test set, and the security condition that made a system eligible is unmeasured for it. It is the first candidate for a new pre-registered study (section F).

## E. Correction: sample standard deviations

`results/tables.md` was written by the frozen `scripts/report.py`, which uses `np.nanstd` (population sd, ddof = 0). With 5 folds the sample sd (ddof = 1) is larger by a factor √(5/4) ≈ 1.118. Means, paired differences, p values and bootstrap intervals are unaffected. Headline rows with the sample sd:

| system | packets | main EER dev | TAR@1%FAR dev | EER locked | TAR@1%FAR locked |
|---|---|---|---|---|---|
| crnn_plda | 1 | 4.43 ± 0.70 | 87.36 ± 4.89 | 7.01 ± 0.25 | 55.52 ± 7.09 |
| crnn_plda | 4 | 3.16 ± 1.09 | 90.16 ± 5.13 | 6.59 ± 0.54 | 45.15 ± 11.92 |
| crnn_cos | 1 | 5.31 ± 0.37 | 81.81 ± 5.03 | 7.18 ± 0.32 | 66.70 ± 3.42 |
| crnn_cos | 4 | 3.50 ± 0.45 | 86.94 ± 5.01 | 5.78 ± 0.24 | 66.88 ± 7.29 |
| fusion_cos | 1 | 5.00 ± 0.29 | 81.85 ± 5.00 | 6.36 ± 0.30 | 65.99 ± 3.49 |
| fusion_cos | 4 | 3.13 ± 0.65 | 87.89 ± 5.59 | 5.26 ± 0.32 | 65.72 ± 9.57 |
| fusion_plda | 1 | 4.23 ± 0.60 | 87.75 ± 6.05 | 6.31 ± 0.33 | 59.35 ± 5.86 |
| fusion_plda | 4 | 2.66 ± 1.13 | 91.84 ± 6.15 | 6.23 ± 0.55 | 43.22 ± 9.92 |

## F. What this changes

* **H4 holds as pre-registered** (EER 7.01 % inside 1.66–8.61 %), and the claim it supports is unchanged: `crnn_plda` keeps working at **new receivers** for devices from the development collection (ManyTx TAR 81.2 % at 1 % FAR vs 87.4 % in development).
* **It does not transfer to never-seen hardware.** For the 11 new transmitters `crnn_plda` accepts 13 % of genuine packets at 1 % FAR; most genuine packets of a new device are refused, so its owner is asked again and again or locked out. The recommendation and the conditions of use (`docs/model_card.md`) now exclude this case and send it to a human or to re-training.
* **The pre-registered H4 used EER only.** It should have included TAR at the operating FAR; a future pre-registration should state an acceptance condition on TAR@1%FAR per device group.
* **Next study (pre-register before running):** `fusion_cos` and `crnn_cos` on never-seen hardware, including the spectrum-copy attack on the locked receivers, which was measured only for `crnn_plda`; and a PLDA re-estimated from a few enrolled new devices (does adapting the within-device covariance close the gap?). This needs fresh never-seen data, because the current locked test has now been looked at.

