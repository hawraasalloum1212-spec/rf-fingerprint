# Results (5 folds: [0, 1, 2, 3, 4])

EER and TAR in percent, mean ± sd over folds. Main = mean of the two week-later protocols (seen and unseen receivers), unseen claimed devices against unseen attackers, matched two-session templates, quality check `per_rx`.

## Systems and comparators

| system | packets | main EER | TAR@1%FAR | FAR at the 1% threshold | look-alike FAR at 1% | week/seen-rx EER | week/unseen-rx EER | same-day/seen-rx EER |
|---|---|---|---|---|---|---|---|---|
| crnn_cos | 1 | 5.31 ± 0.33 | 81.81 ± 4.50 | 1.52 ± 0.41 | 5.60 ± 2.31 | 6.73 ± 0.74 | 3.88 ± 1.15 | 6.67 ± 0.82 |
| crnn_cos | 4 | 3.50 ± 0.40 | 86.94 ± 4.48 | 1.70 ± 0.50 | 5.66 ± 2.61 | 4.11 ± 0.42 | 2.89 ± 0.98 | 3.01 ± 0.91 |
| crnn_plda | 1 | 4.43 ± 0.62 | 87.36 ± 4.38 | 1.07 ± 0.35 | 4.12 ± 2.56 | 5.58 ± 0.31 | 3.28 ± 1.10 | 4.90 ± 0.68 |
| crnn_plda | 4 | 3.16 ± 0.97 | 90.16 ± 4.58 | 1.06 ± 0.36 | 3.55 ± 1.95 | 3.76 ± 1.09 | 2.56 ± 0.88 | 1.11 ± 0.63 |
| fusion_cos | 1 | 5.00 ± 0.26 | 81.85 ± 4.47 | 1.63 ± 0.58 | 5.76 ± 3.25 | 6.24 ± 0.56 | 3.77 ± 0.77 | 6.38 ± 0.86 |
| fusion_cos | 4 | 3.13 ± 0.58 | 87.89 ± 5.00 | 1.64 ± 0.62 | 5.77 ± 3.65 | 3.70 ± 0.41 | 2.56 ± 0.85 | 2.89 ± 1.19 |
| fusion_plda | 1 | 4.23 ± 0.54 | 87.75 ± 5.41 | 1.18 ± 0.44 | 4.07 ± 2.44 | 5.16 ± 0.39 | 3.29 ± 0.81 | 4.70 ± 0.80 |
| fusion_plda | 4 | 2.66 ± 1.01 | 91.84 ± 5.50 | 0.97 ± 0.36 | 2.74 ± 1.56 | 3.18 ± 1.07 | 2.14 ± 0.98 | 1.20 ± 0.68 |
| spec_cos | 1 | 5.89 ± 0.28 | 66.09 ± 5.73 | 1.39 ± 0.36 | 4.54 ± 2.08 | 6.94 ± 0.25 | 4.85 ± 0.65 | 7.11 ± 1.40 |
| spec_cos | 4 | 4.07 ± 0.55 | 77.18 ± 5.95 | 1.38 ± 0.49 | 4.42 ± 2.76 | 4.49 ± 0.45 | 3.66 ± 0.67 | 4.11 ± 1.72 |
| spec_plda | 1 | 5.22 ± 0.55 | 76.72 ± 7.35 | 1.39 ± 0.52 | 4.22 ± 1.96 | 6.15 ± 0.69 | 4.29 ± 0.62 | 5.34 ± 0.74 |
| spec_plda | 4 | 3.44 ± 1.22 | 86.86 ± 6.95 | 1.15 ± 0.52 | 3.09 ± 2.10 | 4.02 ± 1.23 | 2.86 ± 1.23 | 1.99 ± 0.82 |
| lda_cos | 1 | 9.79 ± 2.18 | 69.91 ± 7.80 | 1.15 ± 0.35 | 3.23 ± 2.04 | 10.85 ± 2.30 | 8.73 ± 2.23 | 7.72 ± 1.00 |
| lda_cos | 4 | 7.20 ± 2.49 | 79.01 ± 6.76 | 1.11 ± 0.33 | 2.70 ± 1.95 | 7.60 ± 2.40 | 6.81 ± 2.72 | 2.93 ± 0.77 |
| nonml | 1 | 13.82 ± 1.24 | 18.89 ± 2.55 | 1.08 ± 0.22 | 2.26 ± 0.52 | 14.87 ± 1.65 | 12.77 ± 1.24 | 13.04 ± 1.02 |
| nonml | 4 | 11.80 ± 1.27 | 20.65 ± 4.58 | 1.30 ± 0.29 | 2.62 ± 0.46 | 12.88 ± 1.57 | 10.73 ± 1.42 | 10.36 ± 1.14 |
| nonml_cfo_only | 1 | 13.82 ± 1.24 | 18.89 ± 2.55 | 1.08 ± 0.22 | 2.26 ± 0.52 | 14.87 ± 1.65 | 12.77 ± 1.24 | 13.04 ± 1.02 |
| nonml_cfo_only | 4 | 11.80 ± 1.27 | 20.65 ± 4.58 | 1.30 ± 0.29 | 2.62 ± 0.46 | 12.88 ± 1.57 | 10.73 ± 1.42 | 10.36 ± 1.14 |
| oracle_cos | 1 | 13.17 ± 1.06 | 42.71 ± 7.95 | 1.19 ± 0.43 | 4.45 ± 0.79 | 14.03 ± 1.22 | 12.32 ± 1.03 | 14.31 ± 2.35 |
| oracle_cos | 4 | 9.17 ± 1.14 | 53.00 ± 7.45 | 1.21 ± 0.36 | 4.75 ± 0.74 | 9.48 ± 0.96 | 8.86 ± 1.59 | 9.32 ± 2.35 |

`nonml`: the weight w of the CFO distance was tuned on training devices only; chosen per fold: [1000.0, 1000.0, 1000.0, 1000.0, 1000.0]. w = 1000 means CFO only (the spectrum template made the training-device EER worse), so when it is chosen in every fold the `nonml` and `nonml_cfo_only` rows are identical by construction.

## Spectrum-copy attack (accepted at the calibrated 1% FAR threshold, among packets that pass the check)

| system | no attack | shift | shift+exact | shift+band | strongest |
|---|---|---|---|---|---|
| crnn_cos | 1.71 ± 0.52 | 9.66 ± 3.40 | 18.57 ± 6.67 | 16.65 ± 6.99 | 18.57 ± 6.67 |
| crnn_plda | 1.26 ± 0.37 | 6.78 ± 1.48 | 20.30 ± 3.61 | 17.62 ± 3.08 | 20.30 ± 3.61 |
| spec_cos | 1.51 ± 0.37 | 10.43 ± 2.69 | 47.71 ± 6.30 | 39.28 ± 5.91 | 47.71 ± 6.30 |
| spec_plda | 1.41 ± 0.56 | 10.42 ± 3.84 | 61.66 ± 7.04 | 53.85 ± 7.57 | 61.66 ± 7.04 |
| fusion_cos | 1.67 ± 0.59 | 10.53 ± 3.23 | 26.37 ± 8.04 | 22.65 ± 7.99 | 26.37 ± 8.04 |
| fusion_plda | 1.35 ± 0.59 | 8.30 ± 1.94 | 40.39 ± 6.88 | 33.86 ± 5.85 | 40.39 ± 6.88 |

## Selection (pre-registered rule)

| system | main EER (m=1) | strongest attack accepted | eligible |
|---|---|---|---|
| crnn_cos | 5.31 | 18.6 | True |
| crnn_plda | 4.43 | 20.3 | True |
| fusion_cos | 5.00 | 26.4 | True |
| fusion_plda | 4.23 | 40.4 | False |
| spec_cos | 5.89 | 47.7 | False |
| spec_plda | 5.22 | 61.7 | False |

**Selected: crnn_plda**

## Paired fold differences against crnn_plda (main EER, m=1; negative = the other is lower)

| other | mean diff (points) | folds lower | paired t p |
|---|---|---|---|
| crnn_cos | +0.87 | 0/5 | 0.013 |
| fusion_cos | +0.57 | 0/5 | 0.098 |
| fusion_plda | -0.21 | 3/5 | 0.461 |
| spec_cos | +1.46 | 0/5 | 0.015 |
| spec_plda | +0.79 | 1/5 | 0.066 |
| lda_cos | +5.36 | 0/5 | 0.004 |
| nonml | +9.39 | 0/5 | 0.000 |
| nonml_cfo_only | +9.39 | 0/5 | 0.000 |
| oracle_cos | +8.74 | 0/5 | 0.000 |

## One-at-a-time ablations of crnn_plda (change of main EER in points against the final design; positive = worse)

| change | packets | mean diff | folds worse | TAR@1%FAR diff |
|---|---|---|---|---|
| template=two_small | 1 | +0.12 | 4/5 | -1.0 |
| template=one | 1 | +3.08 | 5/5 | -10.7 |
| template=pooled | 1 | +2.46 | 5/5 | -25.8 |
| check=none | 1 | +1.75 | 5/5 | -4.1 |
| check=global | 1 | +0.30 | 2/5 | -1.0 |
| template=two_small | 4 | +0.12 | 4/5 | -0.2 |
| template=one | 4 | +3.84 | 5/5 | -11.8 |
| template=pooled | 4 | +2.42 | 4/5 | -25.4 |
| check=none | 4 | +0.93 | 5/5 | -1.8 |
| check=global | 4 | +0.23 | 2/5 | +0.2 |
| average=scores | 4 | -0.22 | 1/5 | +0.4 |

## Training-recipe ablations

3 fold file(s); full numbers in summary.json under `train_ablation`.

One CRNN (seed 0), each arm retrained without one part of the recipe.

| arm | crnn_plda m=1 main EER | diff vs base (points) | folds worse |
|---|---|---|---|
| base | 4.61 ± 0.93 | +0.00 | 0/3 |
| no_hw | 6.37 ± 0.50 | +1.76 | 3/3 |
| no_tgn | 4.96 ± 1.29 | +0.36 | 2/3 |
| random | 4.80 ± 0.90 | +0.19 | 3/3 |

One CRNN (the base arm, seed 0) against the two CRNNs of the candidate systems (same folds and trials).

| system | packets | 1 CRNN | 2 CRNN | gain of the second network (points) | folds where 2 are better |
|---|---|---|---|---|---|
| crnn_cos | 1 | 5.74 ± 0.46 | 5.30 ± 0.42 | +0.44 | 3/3 |
| crnn_cos | 4 | 3.64 ± 0.40 | 3.22 ± 0.07 | +0.43 | 3/3 |
| crnn_plda | 1 | 4.61 ± 0.93 | 4.43 ± 0.79 | +0.18 | 2/3 |
| crnn_plda | 4 | 3.03 ± 1.01 | 2.71 ± 1.02 | +0.32 | 3/3 |

## RIS constraint

5 fold file(s); full numbers in summary.json under `ris`.

Main EER of crnn_plda, one packet. Only the tested packets pass through the RIS; templates and thresholds are those set without it. 'all packets' scores every packet; 'packets that pass' scores only those the quality check accepts (the others are sent again).

| condition | all packets | packets that pass | pass rate of the check |
|---|---|---|---|
| none|clean | 6.18 ± 1.33 | 4.92 ± 0.56 | 90.53 ± 1.99 |
| shape|clean | 6.50 ± 1.20 | 5.02 ± 0.50 | 86.33 ± 1.90 |
| none|20dB | 6.51 ± 1.27 | 5.56 ± 0.71 | 91.17 ± 2.00 |
| shape|20dB | 6.87 ± 1.04 | 5.92 ± 0.61 | 88.32 ± 2.11 |
| random|20dB | 7.71 ± 0.97 | 6.45 ± 0.68 | 85.01 ± 1.97 |
| strongest|20dB | 6.39 ± 1.27 | 5.42 ± 0.65 | 91.55 ± 2.10 |
| none|10dB | 12.43 ± 0.43 | 13.61 ± 0.97 | 31.19 ± 3.71 |
| shape|10dB | 13.04 ± 0.54 | 13.90 ± 1.25 | 29.82 ± 3.49 |
| random|10dB | 16.70 ± 0.57 | 11.10 ± 1.11 | 27.96 ± 2.10 |
| strongest|10dB | 8.30 ± 0.76 | 8.14 ± 0.87 | 79.83 ± 2.46 |
| none|0dB | 37.78 ± 1.59 | none pass | 0.00 ± 0.00 |
| shape|0dB | 38.06 ± 1.38 | none pass | 0.00 ± 0.00 |
| random|0dB | 38.89 ± 1.31 | none pass | 0.00 ± 0.00 |
| strongest|0dB | 27.42 ± 1.43 | none pass | 0.00 ± 0.00 |

## 8-bit edge deployment

1 fold file(s); full numbers in summary.json under `edge`.

Fold 0: dynamic 8-bit quantization of the dense and LSTM layers, CPU, one thread.

| network | MB 32-bit | MB 8-bit | ms/packet 32-bit (1 / batch 256) | ms/packet 8-bit (1 / batch 256) |
|---|---|---|---|---|
| crnn_s0 | 3.02 | 1.52 | 4.95 / 1.55 | 8.60 / 1.91 |
| crnn_s1 | 3.02 | 1.52 | 7.06 / 1.33 | 10.43 / 1.58 |
| spec_s0 | 13.32 | 3.39 | 1.52 / 0.30 | 1.21 / 0.28 |
| spec_s1 | 13.32 | 3.39 | 1.53 / 0.29 | 1.18 / 0.30 |

| system | main EER 32-bit | main EER 8-bit | change (points) | TAR@1%FAR 32-bit | TAR@1%FAR 8-bit |
|---|---|---|---|---|---|
| crnn_cos | 5.25 | 5.21 | -0.04 | 83.1 | 83.9 |
| crnn_plda | 4.93 | 4.99 | +0.06 | 88.5 | 87.9 |
| spec_cos | 5.72 | 5.78 | +0.06 | 72.7 | 72.7 |
| spec_plda | 4.63 | 4.62 | -0.01 | 86.5 | 86.8 |
| fusion_cos | 4.93 | 4.92 | -0.01 | 86.2 | 86.3 |
| fusion_plda | 3.73 | 3.78 | +0.05 | 92.7 | 92.7 |

## Band occlusion

1 fold file(s); full numbers in summary.json under `explain`.

Fold 0: rise of the main EER (points, one packet, no quality check) when one band is removed from templates and tested packets. Base EER: crnn_cos 6.46, crnn_plda 5.77, spec_cos 6.55, spec_plda 5.47, fusion_cos 6.10, fusion_plda 4.80.

| band (MHz) | crnn_cos | crnn_plda | spec_cos | spec_plda | fusion_cos | fusion_plda |
|---|---|---|---|---|---|---|
| -12.50 to -10.94 | +0.58 | +1.10 | +0.33 | +0.62 | +0.28 | +0.76 |
| -10.94 to -9.38 | -0.28 | +0.32 | -0.15 | +0.80 | -0.43 | +0.76 |
| -9.38 to -7.81 | +0.76 | +1.82 | +0.33 | +1.22 | +0.37 | +0.94 |
| -7.81 to -6.25 | +1.51 | +2.88 | +0.45 | +1.06 | +0.18 | +1.21 |
| -6.25 to -4.69 | +2.14 | +3.93 | +0.49 | +1.83 | +1.02 | +2.23 |
| -4.69 to -3.12 | +1.23 | +3.24 | +0.45 | +2.08 | +0.44 | +2.12 |
| -3.12 to -1.56 | +1.87 | +3.57 | +1.55 | +4.10 | +1.39 | +3.53 |
| -1.56 to +0.00 | +4.37 | +6.68 | +5.41 | +5.33 | +3.71 | +5.23 |
| +0.00 to +1.56 | +9.05 | +11.16 | +2.84 | +4.20 | +3.88 | +5.30 |
| +1.56 to +3.12 | +1.54 | +4.75 | +1.51 | +3.45 | +0.46 | +3.28 |
| +3.12 to +4.69 | +5.81 | +8.07 | +1.40 | +2.91 | +2.42 | +3.81 |
| +4.69 to +6.25 | +4.12 | +6.21 | +1.72 | +3.19 | +1.91 | +3.51 |
| +6.25 to +7.81 | +2.44 | +5.82 | +0.86 | +2.39 | +1.06 | +2.40 |
| +7.81 to +9.38 | +1.06 | +3.30 | +1.22 | +2.49 | +0.41 | +1.77 |
| +9.38 to +10.94 | +0.36 | +1.80 | +0.35 | +1.65 | +0.25 | +1.44 |
| +10.94 to +12.50 | +0.04 | +0.66 | -0.14 | +0.39 | -0.09 | +0.18 |

## Locked test (5 fold run(s), receivers and transmitters outside the development data)

Primary system (pre-registered): `crnn_plda`. Thresholds re-estimated at the new receivers from known-device calibration impostors (section 5); 'FAR at dev. threshold' applies the development threshold instead.

| system | packets | EER | TAR@1%FAR | FAR at the 1% threshold | FAR at dev. threshold | EER, claimed new transmitters | EER, claimed ManyTx devices |
|---|---|---|---|---|---|---|---|
| crnn_plda | 1 | 7.01 ± 0.23 | 55.52 ± 6.35 | 1.89 ± 0.31 | 3.08 ± 0.27 | 11.16 ± 0.89 | 5.27 ± 0.61 |
| crnn_plda | 4 | 6.59 ± 0.48 | 45.15 ± 10.66 | 1.81 ± 0.36 | 3.44 ± 0.52 | 12.22 ± 0.87 | 4.33 ± 1.04 |
| crnn_cos | 1 | 7.18 ± 0.28 | 66.70 ± 3.06 | 1.81 ± 0.22 | 2.55 ± 0.28 | 10.06 ± 1.04 | 5.94 ± 0.66 |
| crnn_cos | 4 | 5.78 ± 0.22 | 66.88 ± 6.52 | 2.00 ± 0.42 | 3.02 ± 0.44 | 9.18 ± 1.20 | 4.16 ± 0.63 |
| fusion_cos | 1 | 6.36 ± 0.27 | 65.99 ± 3.12 | 1.96 ± 0.40 | 1.62 ± 0.38 | 9.14 ± 1.23 | 5.47 ± 0.61 |
| fusion_cos | 4 | 5.26 ± 0.29 | 65.72 ± 8.56 | 2.00 ± 0.40 | 1.56 ± 0.31 | 8.61 ± 1.32 | 3.91 ± 0.60 |
| fusion_plda | 1 | 6.31 ± 0.29 | 59.35 ± 5.24 | 1.72 ± 0.33 | 2.59 ± 0.10 | 10.33 ± 0.76 | 4.86 ± 0.64 |
| fusion_plda | 4 | 6.23 ± 0.49 | 43.22 ± 8.87 | 1.75 ± 0.39 | 2.72 ± 0.32 | 11.51 ± 1.08 | 4.15 ± 0.98 |
| lda_cos | 1 | 12.81 ± 1.39 | 46.32 ± 3.78 | 1.09 ± 0.24 | – | 19.98 ± 2.03 | 9.79 ± 2.53 |
| lda_cos | 4 | 10.52 ± 1.77 | 40.73 ± 6.29 | 1.43 ± 0.35 | – | 17.72 ± 2.38 | 7.91 ± 2.88 |
| nonml | 1 | 15.88 ± 1.13 | 18.04 ± 2.84 | 1.15 ± 0.10 | – | 16.84 ± 0.85 | 15.29 ± 1.55 |
| nonml | 4 | 12.99 ± 1.34 | 19.54 ± 4.60 | 1.21 ± 0.13 | – | 11.01 ± 1.47 | 13.33 ± 1.59 |
| oracle_cos | 1 | 14.50 ± 1.07 | 23.33 ± 2.93 | 1.48 ± 0.24 | – | 14.79 ± 1.94 | 14.19 ± 1.40 |
| oracle_cos | 4 | 10.55 ± 1.02 | 35.61 ± 3.95 | 1.48 ± 0.17 | – | 10.37 ± 1.31 | 10.12 ± 1.39 |
| spec_cos | 1 | 7.46 ± 0.46 | 44.80 ± 7.69 | 1.73 ± 0.47 | 2.88 ± 0.47 | 9.81 ± 0.79 | 6.71 ± 0.50 |
| spec_cos | 4 | 5.85 ± 0.60 | 41.94 ± 9.91 | 1.83 ± 0.43 | 3.16 ± 0.57 | 8.57 ± 1.02 | 4.97 ± 0.68 |
| spec_plda | 1 | 7.44 ± 0.59 | 55.50 ± 1.64 | 1.42 ± 0.43 | 3.38 ± 0.47 | 11.44 ± 0.40 | 6.16 ± 0.79 |
| spec_plda | 4 | 6.78 ± 0.57 | 43.48 ± 5.80 | 1.51 ± 0.54 | 4.04 ± 0.60 | 12.17 ± 0.84 | 4.82 ± 0.93 |

Strongest spectrum copy accepted by `crnn_plda` at the re-estimated 1% FAR threshold: 12.56 ± 1.89 (development: 20.30 ± 3.61).

**H4** (PREREGISTRATION.md): locked-test EER of `crnn_plda` with one packet 7.01 %, band 1.66 to 8.61 % → **holds**.
