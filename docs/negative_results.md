# Ideas tested in the tracks and not carried into this repository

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
