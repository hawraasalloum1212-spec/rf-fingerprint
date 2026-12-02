# Negative and null results

## Found in this repository's development runs

Same trials for every comparison (`results/tables.md`; 5 folds unless stated). "Points" are percentage points of the main
EER with one packet unless stated.

| idea | result | where |
|---|---|---|
| fusing the spectrum CNN with the CRNN (`fusion_plda` against `crnn_plda`) | 0.21 points lower EER, not significant (lower in 3 of 5 folds, p = 0.46), but 40.4 % of the strongest copies accepted against 20.3 %: excluded by the pre-registered rule | Systems, Selection |
| PLDA on spectrum-based systems | lowers the EER but raises copy acceptance a lot (spectrum CNN 47.7 → 61.7 %, fusion 26.4 → 40.4 %); for the CRNN only 18.6 → 20.3 % | Spectrum-copy attack |
| spectrum template in the non-ML comparator | worse than the CFO alone on training devices in every fold (EER about 32 % against 17 %); tuning chose CFO only in 5 of 5 folds | note under Systems |
| per-receiver quality check instead of one global check | +0.30 points for the global check, worse in only 2 of 5 folds: no clear gain | Ablations |
| averaging embeddings over 4 packets instead of averaging scores | score averaging is 0.22 points better (embedding averaging worse in 4 of 5 folds) | Ablations |
| a second CRNN (2 seeds instead of 1) | +0.18 points with PLDA (better in 2 of 3 folds), +0.44 with cosine (3 of 3): small, a single CRNN is a half-cost option | Training-recipe ablations (folds 0–2) |
| TGn multipath augmentation | +0.36 points without it, but better without it in 1 of 3 folds: weak support | Training-recipe ablations (folds 0–2) |
| a randomly configured RIS | worse than no RIS (10 dB: 16.7 % against 12.4 %); only the adaptive configuration helps (8.3 %) | RIS constraint |
| the quality check at 10 dB SNR without the RIS | the packets that pass are not more accurate (13.6 % against 12.4 % for all); its value there is refusing 69 % of packets | RIS constraint |
| 8-bit dynamic quantization for speed | halves the CRNN's memory with no accuracy loss (+0.06 points), but makes it slower on a CPU (8.6 against 5.0 ms per packet, fold 0) | 8-bit edge deployment |

## Ideas tested in the tracks and not carried into this repository

Every entry was tested with a control in the original notebooks (`archive/`). They are not rerun here; they explain why
the final design is as simple as it is. H = Hawraa's notebooks (`archive/Hawraa`), Z = Zahraa's (`archive/Zahraa`).

| idea | result | source |
|---|---|---|
| removing the channel with the known preamble before fingerprinting | removes device information with the channel (accuracy 37.5 % → 11.3 %) | H07 |
| complex-valued CNN | worse than a real CNN of the same size (EER 0.151 vs 0.126) | H06 |
| 4-branch multi-view network | gain came from the recurrent branch; superseded by the CRNN | H05 |
| look-alike hard negatives, shorter schedule | no measurable gain (paired bootstrap includes 0) | H09 |
| claim-specific Z-norm, sequential accept/reject rule | Z-norm worse in 5 of 5 folds; sequential rule equal to a fixed 5 packets | H11 |
| day-matched centering, a second CRNN | no effect | H12 |
| BiLSTM before the CNN | worse in 5 of 5 folds | H14 |
| one template per day (max/mean fusion) | no better than one averaged two-day template | H15 |
| test-time template self-update | worse; confident updates add no information | H17, Z32, Z33 |
| hyperparameter search, bagging | validation gain was selection noise; worse on test (p = 0.048) | H18 |
| learned set pooling | no gain over the plain average | H20 |
| virtual receivers (simulated receiver impairments) | do not replace real receivers | H23 |
| more real receivers from the full WiSig release (training only) | slightly worse (EER 0.061 → 0.067 with 4 packets) | H25 |
| RIS through its shape alone; distance-invariant losses, chained/sequential training on ORACLE | no gain across distances | Z04–Z20 |
| WiSig pretraining for ORACLE | does not transfer (different hardware and sample rate) | Z14 |
| transformer, ResNet-1D instead of the small CNN | within 0.4 points | Z35, Z36 |
| score normalisation (T-norm, AS-norm) on the spectrum model | no gain | Z38 |
| session centering | worse in every fold | Z40 |
| per-device thresholds from a device graph | one global threshold stays best | Z44 |
| training with random noise levels | network ignores received strength, main number unchanged | Z54 |
| channel-independent spectral ratio network | nearly immune to the copy, but 3.5 points worse EER | Z55 |
| AND rule of spectrum and ratio networks | cuts the copy by two thirds, misses the bar on new devices | Z59 |
| receiver adversary (gradient reversal) | nothing left to remove (probe 14 % vs 10 % chance) | Z60, H04–H06 |
| medoid / trimmed / weighted templates | the plain average is best | Z61 |
| removing drift directions (NAP, WCCN, LDA) | worse: drift directions also separate devices | Z63 |
| LSTM networks on IQ or spectrum | 10 to 29 % EER | Z62 |

## ORACLE track: exploratory ideas that failed (Aya Oueidat, `oracle/`)

E25-E32 were run on development data only, after the ORACLE study's final untouched test (Z2), with each pass bar
written before the run. None of them changes the ORACLE study's main results. Two passed and are not listed here:
E30, certified early rejection (72-79 % of strangers rejected before the IQ stage, no decision changed), and E31
with a per-device key (linkage 12.5 %, chance 6.2 %). Numbers from `oracle/results/README.md`; tables in
`oracle/results/new_experiments/`, logged verdicts in `oracle/results/logs/`.

| idea | result | source |
|---|---|---|
| competitor margin and step-up against strangers on the final open-set system | fails its bar: at the same genuine acceptance, a stricter global threshold does better | E25 |
| anchor-relative fingerprint ("project everything against one device"), alone and with drift transfer | worse: closest-stranger acceptance 13.9 % against 4.0 % without the anchor | E26 |
| distance estimation (device charting) from the drift subspace that authentication removes | no gain: SNR already carries the distance (error 4.56 vs 4.61 ft) | E27 |
| shrinking the fingerprint by an accuracy rule instead of a worst-pair (security) rule | accuracy-based shrinking doubles the closest-stranger acceptance | E28 |
| competitor elimination: each radio's smallest trait set that rules out every other radio | 2.6-2.9 traits per radio, but no single trait separates 3123D58 from 3123D79 | E29 |
| privacy protection of the fingerprint database by DPGO | about 40 % of devices still linked across networks | E31 (DPGO) |
| per-group gates against spoofing, instead of one full gate | fewer copies accepted, but genuine acceptance drops from 87.8 to 69.4 %: fails / inconclusive | E32 |
