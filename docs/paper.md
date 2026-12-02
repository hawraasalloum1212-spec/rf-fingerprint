# Open-set RF fingerprint authentication of WiFi devices a week after enrollment: a pre-registered comparison with a locked test

Aya Oueidat, Hawraa Salloum, Zahraa Salloum. EECE 490/690, December 2026.

Target community: wireless security (ACM WiSec, IEEE TIFS, IEEE INFOCOM workshops).

## Abstract

RF fingerprinting could let an access point check that a packet comes from the device it claims to be. Published
results often hide two shortcuts. Closed-set tests on one session overstate what the fingerprint can do, and on
multi-receiver data a network can learn the receiver more easily than the transmitter. We test the useful case:
verify a WiFi device **the network never trained on**, **a week after enrollment**, at a receiver that may be **new**,
with thresholds fixed in advance, and against an attacker who copies the claimed device's spectrum. Two student
tracks had reached conflicting conclusions on one design question: does fusing a spectrum CNN with a CRNN help, or does
it only trade security for accuracy? This work is the result of merging Hawraa Salloum's and Zahraa Salloum's notebooks into one pipeline, evaluated on WiSig ManyTx (150 transmitters, 18 receivers,
4 days). We scored every candidate on identical trials in 5 device folds and chose the deployed system with a
pre-registered rule: lowest equal error rate (EER) among systems that accept at most 30 % of the strongest copy
attack. The rule chose two CRNNs with a PLDA back-end (`crnn_plda`, development EER 4.43 ± 0.70 % with one packet,
87.4 % of genuine packets accepted at 1 % false acceptance). It beat a non-ML CFO comparator, a hand-crafted LDA and an
ORACLE-style CNN in 5 of 5 folds by 5.4 to 9.4 points. The fusion was not significantly more accurate (−0.21 points,
p = 0.46) and accepted twice as many copied packets (40.4 % against 20.3 %). On a locked test of 16 receivers and 11
transmitters that no part of the development ever read, the EER rose to 7.01 % and stayed inside the pre-registered
band (H4 holds). An analysis written after the locked test shows what the EER hid: genuine acceptance at 1 % FAR fell
from 87.4 % to 55.5 %. Devices from the development collection kept 81 %, but never-seen transmitters fell to 13 %. On
those transmitters PLDA was worse than plain cosine scoring for every backbone. **The system can be used as a second
factor for device populations like those it was developed on, at new receivers in the same building. It must not
decide alone for hardware it has never seen.**

## 1. Introduction

A WiFi access point authenticates a device by its credentials, and credentials can be stolen. The analog imperfections
of a radio cannot be copied as easily: carrier frequency offset, IQ imbalance, power-amplifier nonlinearity and filter
shape. They could serve as a second factor. Whether a network operator can rely on that depends on a test closer to
use than most published numbers:

* the devices to verify are **not in the training set** (a network cannot be retrained for every new laptop);
* the test happens **days after enrollment** (the fingerprint drifts);
* the receiver may be **one the network never saw**;
* the threshold is **fixed before testing**, from data available at deployment;
* an attacker may **imitate** the device.

Two tracks of this project answered parts of this question with different pipelines and disagreed
(`docs/research_problem.md`). Hawraa's track: a CRNN on raw IQ with a branch of 94 hardware measurements, matched
two-session enrollment and a PLDA back-end. 3.6 % EER with 4 packets, 22.5 % of the strongest copies accepted.
Zahraa's track: a spectrum CNN, a packet quality check and an average of the CNN and a CRNN. 5.0 % EER with one packet,
but 42 % of copies accepted. An independent re-implementation of that average in Hawraa's pipeline found no accuracy
gain. The tracks used different trials, templates and thresholds, so neither could settle the question. The decision
that depends on it is which system to deploy, and whether a fusion is worth its security cost.

**Contributions.** (1) One pipeline, built by merging the notebooks of the two tracks (Hawraa Salloum's `archive/Hawraa` 01–30 and Zahraa Salloum's `archive/Zahraa` 01–68), that scores both tracks' designs and three comparators on identical trials, with
device-, receiver- and day-level separation enforced by code and tests. (2) A pre-registered selection rule and four
hypotheses, frozen by hash before a locked test. (3) One-at-a-time ablations that show which parts of the selected
design matter. (4) The approved constraint, a reconfigurable intelligent surface (RIS) in the room, emulated with
measured BRISC responses, plus an 8-bit edge deployment. (5) A locked-test result with an honest account of where the
pre-registered metric was not enough.

## 2. Related work and the gap

**Closed-set results do not transfer.** ORACLE [1] identifies 16 USRP radios well at the distance it was trained on.
Our reproduction (`archive/Zahraa` nb 02–03) confirms this, and finds chance level (6 to 9 %) at another distance.
That agrees with the about 7 % reported by Zhao et al. [3].

**The receiver is a shortcut.** WiSig [2] was collected with many receivers precisely to expose receiver bias. On
ManyTx, a tree probe on hand features predicts the receiver with 87.7 % accuracy but the transmitter across receivers
with only 8.7 % (`archive/Hawraa` nb 02). A classifier trained naively learns the receiver.

**Published WiSig results are not open-set verification over time.** CRODA-ST [4] adapts to one target receiver with
labelled packets and tests on the same day. DRIFT [5] and related domain-adaptation work add a receiver adversary.
None reports a week-later test of devices the network never saw, at new receivers, with thresholds fixed in advance,
and the effect of a spectrum-copy attacker on the chosen design.

## 3. Question and pre-registered hypotheses

The full text is in `PREREGISTRATION.md`. Sections 1–5 were written before any result of this repository and
section 6 before the freeze. The file is hashed in `lockbox/FROZEN.json`.

* **H1, comparator.** The selected system has a lower main EER than the best comparator in at least 4 of 5 folds.
* **H2, fusion.** The CNN + CRNN fusion lowers the main EER against the CRNN alone and keeps the strongest copy under
  the bar. Negative on security means the gain is bought with spoofability. Inconclusive (inside the fold spread)
  means the simpler system is preferred.
* **H3, design parts.** Each scoring part of the final design lowers the main EER when added back, one at a time.
* **H4, generalization.** On the locked test, the selected system's main EER stays inside its development device-bootstrap
  interval widened by 2 points (band 1.66 to 8.61 %).

**Selection rule.** A candidate is eligible if the strongest spectrum-copy attack is accepted at most 30 % of the time
at its calibrated 1 % FAR threshold. Among eligible candidates the lowest main EER wins, and a simpler eligible
candidate within 0.3 points is preferred.

## 4. Data and protocol

**Data.** WiSig ManyTx, raw (not equalized) packets: 511,515 packets, 150 transmitters, 18 receivers, 4 days in March
2021. Each packet is 256 complex samples (10.24 µs at 25 Msps) of the preamble. The data audit
(`results/data_audit.json`) finds no NaN, no all-zero packet and no exact duplicate across cells.

**Units.** The unit of evaluation is the device. In 5 device folds of 30 unseen devices, 15 are enrolled and claimed
and 15 are attackers that are never enrolled. 120 devices train. 4 receivers are held out and never trained on. Days
03_01 and 03_08 train, 03_15 enrolls, and 03_23 is the week-later test day. That day is never used for training,
templates, thresholds or epoch selection. Templates are the first 10 packets of 03_15 plus the first 10 of 03_08,
taken at the verifying receiver. Reserved packets are never used as queries. Thresholds come only from calibration
impostors (training devices claiming the claimed devices). Epochs are chosen on validation devices and receivers held
out of training. `src/rffa/protocol.py` asserts these separations and `tests/test_protocol.py` checks them.

**Main number.** EER with one packet, averaged over the two week-later protocols (seen and unseen receivers), with the
per-receiver quality check. A packet that fails the check is replaced by another packet of the same link ("ask
again"). Also reported: TAR at 1 % and 0.1 % FAR, FAR at the calibrated threshold, look-alike FAR, and 4-packet
results. Uncertainty: mean ± sample sd over folds, paired fold differences, and a 90 % device bootstrap.

## 5. Systems and comparators

**Networks.** `crnn`: a CRNN on raw IQ with a branch of 94 hardware measurements (waveform, PSD and short-training-field
features), trained with ArcFace [7] and a receiver-matched contrastive loss, with TGn channel augmentation. `spec`: a
spectrum CNN with a cross-day contrastive loss and multipath augmentation. Two seeds per family; embeddings are averaged.

**Back-ends.** Cosine scoring after receiver centering, or PLDA [6] trained on training devices. `fusion` averages
the standardised scores of the CRNN and spectrum families. That gives six candidates: {crnn, spec, fusion} ×
{cos, plda}.

**Comparators**, on the same trials, templates, quality check and thresholds:
* a non-ML CFO + spectrum-template distance, with its weight tuned on training devices only;
* a hand-crafted feature LDA;
* an ORACLE-style CNN [1].

## 6. Development results (5 folds)

Full tables are in `results/tables.md`. Values below use the sample sd.

| system | main EER, 1 packet | TAR@1%FAR | strongest copy accepted | eligible |
|---|---|---|---|---|
| **crnn_plda** (selected) | **4.43 ± 0.70** | 87.4 | 20.3 | yes |
| crnn_cos | 5.31 ± 0.37 | 81.8 | 18.6 | yes |
| fusion_cos | 5.00 ± 0.29 | 81.9 | 26.4 | yes |
| fusion_plda | 4.23 ± 0.60 | 87.8 | 40.4 | no |
| spec_plda | 5.22 ± 0.61 | 76.7 | 61.7 | no |
| spec_cos | 5.89 ± 0.31 | 66.1 | 47.7 | no |
| lda_cos | 9.79 ± 2.44 | 69.9 | — | comparator |
| oracle_cos | 13.17 ± 1.18 | 42.7 | — | comparator |
| nonml | 13.82 ± 1.39 | 18.9 | — | comparator |

**H1 is supported.** `crnn_plda` is lower than every comparator in 5 of 5 folds: LDA +5.36 points, ORACLE-style CNN
+8.74, non-ML +9.39 (paired t, p ≤ 0.004). The non-ML weight chose CFO only in every fold: the spectrum template made
the training-device EER worse.

**H2 is negative on security.** `fusion_plda` is 0.21 points lower than `crnn_plda`, which is inside the fold spread
(lower in 3 of 5 folds, p = 0.46). It also accepts 40.4 % of the strongest copies, so it is excluded. `fusion_cos` is
eligible but 0.57 points higher (0 of 5 folds lower, p = 0.098). The fusion averages 4 networks against 2, so even its
small gain may partly be ensemble size. Fusion therefore adds spoofability, and no accuracy gain we can distinguish.
That resolves the contradiction between the tracks in favour of the simpler CRNN system.

**H3, which parts matter** (one at a time, change of main EER when the part is removed):
* Needed:
  * two-session templates: one session +3.08 points, pooled sessions +2.46, worse in 5 of 5 folds;
  * the quality check: none +1.75, 5 of 5;
  * PLDA over cosine: +0.87, 5 of 5;
  * in training, the hardware branch: removing it costs +1.76 points, 3 of 3 folds.
* Not shown to be needed:
  * a per-receiver check instead of a global one (+0.30, 2 of 5);
  * embedding averaging at 4 packets (score averaging is 0.22 points better);
  * TGn augmentation (+0.36, 2 of 3);
  * a second CRNN (+0.18 with PLDA, 2 of 3). A single CRNN is a half-cost option.

**Selected system: `crnn_plda`**, chosen by the pre-registered rule before the locked test was opened.

## 7. Security: the spectrum-copy attack

The attacker transmits from its own radio, shifts its carrier to the claimed device's CFO, and filters its signal to
the claimed device's spectrum ("exact") or a band approximation. The strongest variant is accepted by `crnn_plda`
20.3 ± 4.0 % of the time at the calibrated 1 % threshold, against 1.3 % for an ordinary impostor. Spectrum-based
systems are far easier to fool (47.7 to 61.7 %), and PLDA on spectrum embeddings makes this worse. A fingerprint is
therefore a second factor, never the only one. On the locked test, the strongest copy was accepted 12.6 ± 2.1 % of
the time.

## 8. Approved constraint: an RIS in the room, and edge hardware

Only the tested packets pass through measured BRISC RIS responses. Templates and thresholds stay as set without the
RIS. Results for `crnn_plda`, on packets that pass the check (`results/tables.md`, RIS section):

* **20 dB SNR:** EER 5.4–6.5 %, and 85–92 % of packets pass.
* **10 dB SNR:**
  * without RIS, or with a random configuration, only 28–31 % of packets pass, and the EER on those is 11–14 %;
  * a random RIS configuration is worse than no RIS (all packets: 16.7 % against 12.4 %);
  * the adaptive configuration, which picks the strongest response, keeps 80 % of packets passing at 8.1 % EER.
* **0 dB SNR:** no packet passes the check. The system refuses rather than guesses (EER on all packets 27–39 %).

The RIS rows use a different trial set from the main table: failing packets are dropped and the two protocols are
pooled. Their no-RIS value (4.92 %) is therefore not comparable with 4.43 %. With the check off, the RIS pipeline
reproduces the main result fold by fold (`docs/model_card.md`).

**Edge.** Dynamic 8-bit quantization changes the EER by at most 0.06 points and halves the CRNN to 1.5 MB. It is
slower than 32-bit on one CPU thread when packets arrive one at a time (8.6 against 5.0 ms per packet), and fast in
batches (1.6–1.9 ms).

**Where the system remains useful:** SNR of 20 dB or more, or 10 dB with an adaptive RIS, at the cost of re-asking
about 1 packet in 5. Below that, the check refuses and the device has to be handed to another factor.

## 9. Locked test

**Design** (`PREREGISTRATION.md` §5–6, `lockbox/`). The test day 03_23 at 16 receivers outside ManyTx, chosen from
packet counts only. Claimed devices per fold: the fold's 15 unseen ManyTx devices plus 11 transmitters outside ManyTx
that no notebook ever read. Attackers: 15 + 12. Everything learned is reused unchanged. Only label-free quantities are
re-estimated at the new receivers: receiver means, quality-check references and thresholds from known-device
impostors. The code was hashed before the test (`lockbox/FROZEN.json`), and the download and run refuse to start if
any frozen file changed. Every access is in `lockbox/ACCESS_LOG.md`. That includes two accidental notebook runs before
the real one, in which no test-day file was read or scored.

**Pre-registered result.** `crnn_plda`, one packet: EER **7.01 ± 0.25 %** over the 5 fold runs (90 % device bootstrap,
mean over folds 5.0–9.1 %). It is inside the band 1.66–8.61 %, so **H4 holds**. About 10,000 genuine and 10,000
impostor trials per fold, with genuine coverage of 98–100 %.

**What the EER did not show** (analysis after the test, `results/lockbox_analysis.md`, exploratory). The pre-registration
fixed EER as the H4 statistic. TAR at the operating point tells a different story:

| | development | locked test |
|---|---|---|
| EER | 4.43 % | 7.01 % (+2.6 points) |
| genuine packets accepted at 1 % FAR | 87.4 % | **55.5 %** (−31.8 points) |
| ManyTx devices at the new receivers | — | 81.2 % |
| **11 never-seen transmitters** | — | **13.1 %** |
| FAR at the calibrated 1 % threshold | 1.07 % | 1.89 % |

New receivers cost a few points. New hardware is where the system breaks. Two explanations predict different patterns,
and we tested both on the committed results:

* **(i) The networks separate unfamiliar hardware less well.** With plain cosine scoring, which adds nothing learned from
  training devices, the new transmitters already lose about half their acceptance against ManyTx devices at the same
  receivers (`crnn_cos` 38.4 % against 77.8 %).
* **(ii) The PLDA layer does not transfer.** PLDA learns from training devices which directions vary within a device.
  On the new transmitters, PLDA has a worse EER than cosine on the same embeddings in 5 of 5 folds **for every
  backbone** (+1.1 to +3.6 points). On ManyTx devices at the same receivers it is better or level, as in development.
  For the CRNN, PLDA cuts genuine acceptance on new transmitters from 38.4 % to 13.1 % (5 of 5 folds).

Both hold. The networks generalise only partly to new hardware, and PLDA, the part that gained 0.87 points in
development, makes it worse. Development could not show this, because it contained no hardware from outside the
ManyTx collection.

**The rejected alternative.** On the locked test, `fusion_cos` beats `crnn_plda` in 5 of 5 folds (EER −0.65 points,
p = 0.003; TAR +10.5 points). The gain is mainly on the new transmitters (+27.5 points). We do **not** change the
selection. Choosing on the locked test would be selection on test data. Also, `fusion_cos`'s resistance to the copy
attack was measured only in development (26.4 ± 8.0 %, close to the 30 % bar) and not on the locked test.

**Caveat.** The 11 new transmitters and the 16 receivers are the same in every fold. Fold spreads therefore understate
the uncertainty about new hardware (effectively n = 11 devices), and the per-trial scores needed for a device bootstrap
of this subset were not saved. The direction of the effect is consistent across folds and backbones. Its size is
uncertain.

## 10. Failure analysis

* **Look-alike devices.** These are the impostors most similar to the claimed device, defined independently of the model. They are accepted 4.1 % of the time at the 1 % threshold in development, and 5.3 % on the locked
  test (3.6–6.3 % over folds).
* **What the network reads.** Removing one 1.56 MHz band from templates and queries (fold 0) costs up to +11.2 points
  near the carrier (0 to +1.56 MHz). The band edges cost only +0.7 to +1.1. The system reads the signal, not the
  receiver's filter edges.
* **Calibration drift.** At new receivers, thresholds set from known-device impostors let through 1.9 % of impostors
  instead of 1 %.
* Negative results, and ideas abandoned in the tracks with their controls, are in `docs/negative_results.md`.

## 11. Responsible use

* **Spoofing**, the most consequential risk, was tested. It shaped the design: the security bar excluded the most
  accurate fusion. About 1 in 5 of the strongest copies still passes, so the fingerprint must not be the only factor.
* **Who is harmed by rejection.** The owner of a device the system rejects too often gets locked out or asked again
  and again. The locked test shows who that is: owners of hardware types not seen in development. The model card
  therefore requires a human to approve such devices (`docs/model_card.md`, conditions of use).
* **Data.** Public lab radios, with no personal data.
* **Limits of the claims.** One building and one capture campaign. Static links. No adaptive attacker that knows the
  network.

## 12. Recommendation

* **Use** `crnn_plda` as a second authentication factor:
  * for devices of a hardware population represented in training;
  * enrolled with 10 + 10 packets from two sessions a week apart;
  * at receivers in the same environment, including new ones (re-estimate the threshold there from measured impostors);
  * at an SNR of 20 dB or more, or 10 dB with an adaptive RIS.
* **Do not use it alone**, under any condition (copy attack).
* **Do not use it for unfamiliar hardware.** Hand those devices to an operator. This is a change from the
  recommendation before the locked test.
* **Retain the current method** (credentials only, or manual approval) wherever these conditions cannot be checked.

**How the decision evolved.**
* Initial finding: the two tracks disagreed on fusion.
* Follow-up on matched trials: fusion bought no measurable accuracy and doubled copy acceptance, so the simpler CRNN was
  kept.
* Locked test: EER confirmed generalisation to new receivers.
* Post-hoc analysis: the PLDA layer that won in development does not transfer to new hardware. The
  recommendation is now limited to known hardware populations.

**Next study, to be pre-registered before it runs, on fresh never-seen data:**
* `crnn_cos` and `fusion_cos` on new hardware, including the copy attack at the new receivers;
* PLDA re-estimated from a few enrolled new devices;
* an acceptance condition on TAR at 1 % FAR per device group, not on EER alone.

## Reproducibility

* Every step is one script with a resumable Colab notebook (`README.md`). Every result file stores its configuration
  hash.
* A rerun is accepted if every candidate's main EER is within 0.5 points per fold and 0.3 points on the 5-fold mean,
  and the selection is unchanged. `scripts/compare_reproduction.py` checks this.
* The post-hoc analysis is `python scripts/analyze_lockbox.py`. It runs on the committed result files only, with no GPU
  and no data.
* Who did what: `docs/contributions.md`.

## References

[1] K. Sankhe, M. Belgiovine, F. Zhou, S. Riyaz, S. Ioannidis, K. Chowdhury. ORACLE: Optimized Radio clAssification
through Convolutional neuraL nEtworks. IEEE INFOCOM 2019.
[2] S. Hanna, S. Karunaratne, D. Cabric. WiSig: A Large-Scale WiFi Signal Dataset for Receiver and Channel Agnostic RF
Fingerprinting. IEEE Access, 2022.
[3] Zhao et al. IEEE INFOCOM 2024 (ORACLE across distances, about 7 % accuracy).
[4] Yao et al. CRODA-ST, 2026 (receiver adaptation on WiSig).
[5] DRIFT, 2025 (receiver-adversarial training on WiSig).
[6] S. Ioffe. Probabilistic Linear Discriminant Analysis. ECCV 2006.
[7] J. Deng, J. Guo, N. Xue, S. Zafeiriou. ArcFace: Additive Angular Margin Loss for Deep Face Recognition. CVPR 2019.
