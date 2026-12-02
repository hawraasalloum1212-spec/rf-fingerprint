# Selection under the RIS constraint (descriptive)

Written after the locked test by `analysis/analyze_ris_ranking.py` from `results/summary.json` (`ris`, 5 development folds). EER in percent, one packet, mean over folds; in brackets, the number of folds in which the system is lower than the selected `crnn_plda`. 'all' = mean of the two week-later protocols' EERs on every packet. 'pass' = EER of the two protocols pooled, on the trials whose packet passes the quality check (a failing packet is dropped, not replaced). Templates and thresholds are those set without the RIS and without the quality check, so neither column is comparable with the main table's 4.43 %. 'shape' = a random configuration's spectral shape with its power kept (left out of the first version of this report). Lowest eligible value per row in bold. `fusion_plda` is shown for reference; it is excluded by the security bar.

| condition | crnn_plda all | crnn_plda pass | crnn_cos all | crnn_cos pass | fusion_cos all | fusion_cos pass | fusion_plda all | fusion_plda pass | best eligible (all packets) |
|---|---|---|---|---|---|---|---|---|---|
| none, clean | **6.18** | **4.92** | 7.59 (0/5) | 5.85 | 7.12 (0/5) | 5.53 | 5.88 (4/5) | 4.60 | crnn_plda |
| shape, clean | **6.50** | **5.02** | 7.97 (0/5) | 5.98 | 7.22 (1/5) | 5.52 | 6.00 (5/5) | 4.63 | crnn_plda |
| strongest, 20dB | **6.39** | **5.42** | 7.74 (0/5) | 6.49 | 7.12 (0/5) | 5.88 | 6.00 (5/5) | 5.03 | crnn_plda |
| none, 20dB | **6.51** | **5.56** | 7.76 (0/5) | 6.52 | 7.08 (2/5) | 5.89 | 6.27 (4/5) | 5.35 | crnn_plda |
| shape, 20dB | **6.87** | **5.92** | 8.25 (0/5) | 6.87 | 7.29 (2/5) | 6.12 | 6.53 (4/5) | 5.65 | crnn_plda |
| random, 20dB | **7.71** | **6.45** | 9.16 (0/5) | 7.53 | 8.38 (0/5) | 6.85 | 7.93 (1/5) | 6.61 | crnn_plda |
| strongest, 10dB | **8.30** | 8.14 | 9.38 (0/5) | 8.84 | 8.48 (2/5) | **7.99** | 9.28 (0/5) | 9.34 | crnn_plda |
| none, 10dB | 12.43 | 13.61 | 12.57 (3/5) | 13.00 | **11.67 (4/5)** | **11.87** | 15.37 (0/5) | 17.43 | fusion_cos |
| shape, 10dB | 13.04 | 13.90 | 13.22 (2/5) | 13.22 | **12.13 (5/5)** | **12.40** | 15.97 (0/5) | 17.46 | fusion_cos |
| random, 10dB | 16.70 | 11.10 | 17.33 (1/5) | 11.56 | **16.27 (3/5)** | **10.78** | 19.42 (0/5) | 13.86 | fusion_cos |
| strongest, 0dB | 27.42 | — | **25.56 (3/5)** | — | 26.34 (4/5) | — | 30.93 (0/5) | — | crnn_cos |
| none, 0dB | 37.78 | — | **36.17 (4/5)** | — | 36.98 (3/5) | — | 39.49 (0/5) | — | crnn_cos |
| shape, 0dB | 38.06 | — | **36.36 (4/5)** | — | 37.39 (3/5) | — | 40.09 (0/5) | — | crnn_cos |
| random, 0dB | 38.89 | — | **37.91 (3/5)** | — | 38.51 (3/5) | — | 40.50 (0/5) | — | crnn_cos |

## Reading

* **Clean and 20 dB: the selection holds.** `crnn_plda` is the best eligible system in every condition; `fusion_cos` is lower in at most 2 of 5 folds.
* **10 dB without the adaptive RIS: the selection reverses.** `fusion_cos` is lower than `crnn_plda` (no RIS -0.76 points, 4/5 folds; shape-only RIS -0.91, 5/5; random RIS -0.43, 3/5), also on the packets that pass (11.87 vs 13.61 %). Only about 30 % of packets pass the check there, so this is a regime where the system is barely usable anyway.
* **10 dB with the adaptive RIS: level.** `crnn_plda` 8.30 vs `fusion_cos` 8.48 % (2/5 folds); the adaptive RIS restores the selected system's position.
* **0 dB: `crnn_cos` is lowest** (36.17 vs 37.78 %), but every system is above 25 % and no packet passes the check, so the ranking has no practical meaning.
* **The PLDA advantage shrinks as the link degrades.** `crnn_cos` − `crnn_plda`: +1.41 points clean, +1.25 at 20 dB, +0.14 at 10 dB, -1.61 at 0 dB. The excluded `fusion_plda` goes from the lowest EER at 20 dB (except with a random RIS) to the highest of the four at 10 dB without the adaptive RIS. As on the never-seen transmitters of the locked test (`results/lockbox_analysis.md`, section C), the PLDA back-end, learned on clean training conditions, helps less when the test conditions move away from them.
* **Not measured:** the copy attack under the RIS. Whether `fusion_cos` would still pass the security bar at 10 dB is unknown.

**Conclusion for readers.** The pre-registered choice (`crnn_plda`) holds wherever the system is usable: SNR of 20 dB or more, or 10 dB with the adaptive RIS. Below that, the ranking is unstable and the quality check refuses most or all packets, so the choice of system matters less than handing the device to another factor.
