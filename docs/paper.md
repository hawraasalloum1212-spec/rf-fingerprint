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
those transmitters PLDA was worse than plain cosine scoring for every backbone. This rests on 11 transmitters, the same
in every fold: the direction holds in 5 of 5 folds for every learned system, but the size of the drop is uncertain. **The system can be used as a second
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
That agrees with the about 7 % reported by Zhao et al. [3]. The third track of this project (`oracle/`, Aya Oueidat)
shows what changes that result on the same dataset. An 802.11a receiver first removes the channel, then authentication
uses hand-defined hardware traits that depend mostly on the radio, not the distance (ICC 0.997 for the CFO). With
these, verification holds at distances never seen in training: 87.1 % genuine acceptance on samples never processed
before (`oracle/README.md`). On WiSig, the simplest version of that idea, removing the channel with the known preamble,
also removed device information (`docs/negative_results.md`). The WiSig study therefore learns the fingerprint from
raw IQ instead.

**The channel and the receiver are shortcuts.** Al-Shawabka et al. [8] showed that the wireless channel strongly
affects what deep RF fingerprinting learns, and that accuracy drops when the test channel differs from the training
channel. A model trained on one frequency channel can fall to chance on the others [9]. WiSig [2] was collected with
many receivers precisely to expose receiver bias. On ManyTx, a tree probe on hand features predicts the receiver with
87.7 % accuracy but the transmitter across receivers with only 8.7 % (`archive/Hawraa` nb 02). A classifier trained
naively learns the receiver. Hand-designed features that the channel cannot easily change, such as power-amplifier
nonlinearity with memory [10], are one answer. Our branch of 94 hardware measurements follows the same idea.

**Training the receiver out of the network.** Shen et al. [11] train against a receiver classifier with adversarial
training on LoRa, then combine several receivers and fine-tune. DRIFT [5] adds a receiver adversary and separates
receiver and transmitter features in the latent space, on WiSig. IB-RFF [12] uses an information bottleneck to remove
receiver information without receiver labels, and reports results across receivers and across days on WiSig. Ma et
al. [13] handle the channel and the receiver together with contrastive pretraining and a Siamese network on LoRa. As
far as their published descriptions state, these papers evaluate the identification of transmitters seen in training.

**Open set across receivers.** CRODA-ST [4] is the closest work: open-set RF fingerprinting across receivers on WiSig
ManyTx. It rebuilds the known-class references at the target receiver from a small set of labelled enrollment
packets, and adapts the model so that a rejection threshold transfers between receivers. Its known classes are
classes the model was trained on.

**What a fingerprint identifies.** Han [14] asks whether a fingerprint separates individual units or only their
hardware family, with held-out devices and a pre-registered replication. Our locked test meets the same question in
practice (section 9): devices from the development collection keep most of their acceptance, never-seen hardware
does not.

**Back-ends from speaker verification.** PLDA [6] comes from speaker verification, where nuisance attribute
projection [15] removes a session or channel subspace from the embeddings. Our receiver centering is the simplest
case of that idea: it removes only the mean embedding of each receiver.

**The gap.** Published accuracies collapse whenever one test condition is moved towards deployment:
* ORACLE falls from over 99 % to about 7 % at another distance [1, 3];
* a changed channel takes a CNN from 85 % to 9 % [8];
* another frequency channel takes MCC from above 0.9 to below 0.05 [9];
* an unseen receiver takes WiSig from 99 % to under 33 % [2];
* power-cycling between sessions halves accuracy [16].

The closest open-set work, CRODA-ST, still degrades across days despite labelled adaptation at the target receiver
[4]. The evidence, checked against each paper, is tabulated in `docs/research_problem.md`. None of these works reports
a week-later test of devices the network never saw, at new receivers, with thresholds fixed in advance, and the effect
of a spectrum-copy attacker on the chosen design. Yet that is the test a network operator needs before deciding
whether to deploy an RF fingerprint as a second factor, and which system to deploy. We also know of no RF
fingerprinting study that selects its system under a security constraint and then reports a locked test.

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
* an ORACLE-style CNN [1], trained on the same training devices of each fold.

**Why these comparators, and why not CRODA-ST or DRIFT.** The strongest comparator for our question is each track's
own best system. Both compete here on identical trials: Zahraa's fusion and Hawraa's CRNN + PLDA, plus their
single-family and cosine variants. The three outside comparators span the simpler options a reader would try first:
no learning (CFO), classical features (LDA) and the published closed-set CNN (ORACLE). We did not reimplement the two
recent WiSig methods cited in section 2, for two reasons.

* **CRODA-ST [4] adapts the model at the target receiver; our system does not.** Both use labelled enrollment
  packets at the verifying receiver: ours takes 10 + 10 packets per claimed device, but only as templates. The
  networks and the PLDA are never changed after training. CRODA-ST uses its enrollment packets to adapt the model
  to the receiver, and its known classes were seen in training. A fair comparison needs a protocol in which both
  methods get the same enrollment packets, the claimed devices are new and the test is a week later. We did not
  build it, so CRODA-ST itself remains untested in our setting. CRODA-ST has no public implementation: neither the paper nor any repository we could find provides code (checked 2026-12-03). Reimplementing it from the description alone would give a baseline whose faithfulness we could not verify, and a weakened version of a competitor is not a fair comparator. We therefore tested its mechanism as a controlled substitute instead (below), and state what that substitute leaves out.
  **Its mechanism was tested as a controlled substitute** (`archive/Zahraa` nb 56–57), as DRIFT's was (below). The
  spectrum network was fine-tuned with each device's enrollment packets and a contrastive loss that pulls the same
  device together across receivers. Everything else (folds, data, thresholds, quality check) was kept as the control.
  This corresponds to the first of CRODA-ST's two components, its structure anchoring (target-class anchoring plus
  cross-receiver contrast). The second, rejection-oriented alignment, was not tested. In CRODA-ST's own ablation, the
  first component alone leaves 23.6 % false accepts at 90 % genuine acceptance, and the full method 4.7 % [4].
  * The main EER fell from 6.15 to 5.67 %, and from 7.26 to 6.48 % one session later, consistent across folds. It
    missed the pre-set bar for adoption by 0.02 points.
  * Against the copy attack it was not easier to fool: the EER between genuine and forged packets moved from 33.0 to
    32.5 %. Accepted attacker trials at the threshold rose slightly, from 5.4 to 5.9 %.

  Adapting the model at enrollment therefore buys about half a point, which is less than the 0.87 points PLDA gives
  over cosine, and it requires retraining at every enrollment. Two limits: it was tested on the spectrum network, not
  the CRNN, and with Zahraa's six-fold protocol rather than this repository's five folds.
* **DRIFT's [5] central idea was tested directly.** Its key component is a receiver adversary: a small discriminator
  tries to predict the receiver from the embedding, and a gradient reversal layer trains the network against it.
  `archive/Zahraa` nb 60 added exactly this to the spectrum network, with two adversary weights, keeping everything
  else unchanged as a control. Without the adversary, a probe read the receiver at only 13.6 % (chance 10 %); with it,
  13.1 %, and the discriminator stayed near chance throughout training. The EER did not improve. Our training recipe
  (multipath augmentation, cross-session loss, about 100 training devices, templates enrolled at the verifying receiver)
  already leaves almost no receiver information for an adversary to remove. That control is our substitute for DRIFT.
  Two limits: it was run on the spectrum network rather than the CRNN, and DRIFT's full training recipe was not
  reproduced, so we do not claim our system beats DRIFT itself.

**Unequal capacity.** The outside comparators are smaller than the selected system. The ORACLE-style CNN is one
network scored with cosine, against two CRNNs with PLDA. Our own ablations bound how much that can explain: the second
network is worth 0.18 points and PLDA 0.87 points (section 6). Together that is about 1 point, well below the 5.4 to
9.4 point gap to the comparators. Tuning effort was matched where tuning applies: the non-ML weight was chosen on
training devices only, as were all network epochs.

## 6. Development results (5 folds)

Full tables are in `results/tables.md`. Values below use the sample sd (ddof = 1). `results/tables.md` and
`PREREGISTRATION.md` §6 give the population sd (ddof = 0), for example 4.43 ± 0.62 instead of ± 0.70. The means are
the same.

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

**How the RIS is represented.** No RIS hardware was available, so the RIS is *emulated*. Each tested packet is
filtered through a channel response that was *measured* on a real RIS (the BRISC dataset, 10,000 configurations),
and noise is added for the SNR conditions. This captures what an RIS does to the received waveform for a
configuration measured in a real room. It does not capture effects of an over-the-air deployment: the RIS switching
configuration during a packet, coupling with nearby objects, a moving device, or a different room. Those remain
untested, and the results below should be read as "a measured RIS channel applied to real WiSig packets", not as a
field trial.

Only the tested packets pass through the RIS responses. Templates and thresholds stay as set without the RIS. Results for `crnn_plda`, on packets that pass the check (`results/tables.md`, RIS section):

* **20 dB SNR:** EER 5.4–6.5 %, and 85–92 % of packets pass.
* **10 dB SNR:**
  * without RIS, or with a random configuration, only 28–31 % of packets pass, and the EER on those is 11–14 %;
  * a random RIS configuration is worse than no RIS (all packets: 16.7 % against 12.4 %);
  * the adaptive configuration, which picks the strongest response, keeps 80 % of packets passing at 8.1 % EER.
* **0 dB SNR:** no packet passes the check. The system refuses rather than guesses (EER on all packets 27–39 %).

The RIS rows are computed differently from the main table, in three ways:
* a packet that fails the check is dropped, not replaced by another passing packet ("ask again");
* the "packets that pass" EER pools the two protocols, while the "all packets" EER averages them;
* the thresholds and calibration are those of the system without the quality check.

Their no-RIS value (4.92 %) is therefore not comparable with 4.43 %. With the check off, the RIS pipeline reproduces
the main result fold by fold (`docs/model_card.md`). The relative effects of the RIS conditions are unaffected,
because every condition is computed the same way.

**Edge.** Dynamic 8-bit quantization changes the EER by at most 0.06 points and halves the CRNN to 1.5 MB. It is
slower than 32-bit on one CPU thread when packets arrive one at a time (8.6 against 5.0 ms per packet), and fast in
batches (1.6–1.9 ms).

**Does the selection hold under the RIS?** We re-ranked the three systems that passed the security bar in every RIS
condition (`analysis/analyze_ris_ranking.py`, `results/ris_ranking.md`). EER on all packets, mean of 5 folds; the
brackets give the folds in which the system beats `crnn_plda`.

| condition | crnn_plda | fusion_cos | crnn_cos | lowest |
|---|---|---|---|---|
| no RIS, no noise | 6.18 | 7.12 (0/5) | 7.59 (0/5) | crnn_plda |
| 20 dB, no RIS / adaptive RIS | 6.51 / 6.39 | 7.08 (2/5) / 7.12 (0/5) | 7.76 / 7.74 (0/5) | crnn_plda |
| 10 dB, adaptive RIS | 8.30 | 8.48 (2/5) | 9.38 (0/5) | level |
| 10 dB, no RIS | 12.43 | **11.67 (4/5)** | 12.57 (3/5) | fusion_cos |
| 10 dB, RIS shape only | 13.04 | **12.13 (5/5)** | 13.22 (2/5) | fusion_cos |
| 0 dB, no RIS | 37.78 | 36.98 (3/5) | **36.17 (4/5)** | crnn_cos |

The "shape only" condition (a random configuration's spectral shape with its power kept) was left out of the first
version of this table. Its clean and 20 dB rows also favour `crnn_plda` (`results/ris_ranking.md`).

The pre-registered choice holds at 20 dB and above. At 10 dB with the adaptive RIS it is level with `fusion_cos`.
At 10 dB without the adaptive RIS it reverses: `fusion_cos` is 0.76 points lower with no RIS, in 4 of 5 folds, and
0.91 points lower with the shape-only RIS, in 5 of 5 folds. It is also lower on the packets that pass (no RIS: 11.87
against 13.61 %). Only about 30 % of packets pass there, so the system is barely usable
in that regime. At 0 dB no packet passes, so the ranking has no practical meaning. PLDA's advantage over cosine on
the same CRNN shrinks as the link degrades: +1.41 points clean, +1.25 at 20 dB, +0.14 at 10 dB, and −1.61 at 0 dB
(here PLDA is worse). This is the same pattern as on the never-seen transmitters of the locked test (section 9): a
back-end learned under training conditions helps less when the test moves away from them. The copy attack was not run
under the RIS on WiSig, so we do not know whether `fusion_cos` would still pass the security bar at 10 dB.

**The RIS against copy attacks: the ORACLE track (E33, Aya Oueidat, exploratory).** The third track of this project
tested what the WiSig study could not. Real ORACLE recordings of 16 radios were passed through the measured BRISC RIS
channels (y = Hx + n), and the RIS was used as a secret challenge: the access point picks RIS states that the attacker
does not know. Each cell is 64 decisions (16 radios, 4 attempts, 256 frames per decision):

| check | genuine accepted | clone from another place accepted | pre-distorting clone accepted |
|---|---|---|---|
| fingerprint only | 92.2 % | 89.1 % | 82.8 % |
| fingerprint + 1 secret RIS state | 92.2 % | 40.6 % | 23.4 % |
| fingerprint + 4 secret RIS states | 91.4 % | 21.9 % | 14.1 % |

* **The protection works.** Secret RIS states cut accepted clones by a factor of four to six while genuine acceptance
  stays at about 91 %. A static RIS state does not stop the pre-distorting clone (82.8 %).
* **What remains.** About 14 to 22 % of clones still pass, so the fingerprint stays a second factor.
* **What the RIS itself costs.** A plain RIS lowers the ORACLE system's genuine acceptance from 92 % to between 71 and
  82 %, depending on the RIS state.
* **Limits.**
  * The cells are small: one decision is 1.6 points.
  * Three runs were made. At 64 frames per decision the secret states had no effect (60.9 % against 57.8 %), and only
    at the study's standard 256 frames did they work. All three runs are reported in
    `oracle/results/new_experiments/E33_all_runs.md`.
  * The radios transmit at 2.45 GHz and the RIS channels were measured at 5.53 GHz.
  * The attackers are modelled, not over the air.

So the RIS can do more than shape the channel: used as a secret challenge, it is a measurable defence against copied
fingerprints. This is a separate dataset and system, and it was not tested on WiSig.

**Where the system remains useful, and where the conclusion holds.** At an SNR of 20 dB or more, about 1 packet in 10
is asked again and `crnn_plda` is the right choice. At 10 dB with the adaptive RIS, about 1 packet in 5 is asked again
and `crnn_plda` is still as good as any eligible system. Below that, the quality check refuses most or all packets and
the ranking becomes unstable. There the choice of system matters less than handing the device to another factor.

## 9. Locked test

**Design** (`PREREGISTRATION.md` §5–6, `lockbox/`). The test day 03_23 at 16 receivers outside ManyTx, chosen from
packet counts only. Claimed devices per fold: the fold's 15 unseen ManyTx devices plus 11 transmitters outside ManyTx
that no notebook ever read. Attackers: 15 + 12. Everything learned is reused unchanged. Only label-free quantities are
re-estimated at the new receivers: receiver means, quality-check references and thresholds from known-device
impostors. The code was hashed before the test (`lockbox/FROZEN.json`), and the download and run refuse to start if
any frozen file changed. Every access is in `lockbox/ACCESS_LOG.md`. That includes two accidental notebook runs before
the real one, in which no test-day file was read or scored.

**Reading the access log: the test was scored once.** Rows are only ever appended, never changed or removed, and every row written by hand is marked as such.
The log looks busier than one run for three reasons:
* Rows written on Colab are in UTC, rows written on the laptop in local time (UTC+2). The FREEZE row (20:47:11 local)
  is therefore 18:47 UTC, *before* every Colab row below it.
* Some rows were copied by hand from a Colab log, and each such row says so, followed by a NOTE explaining it.
* The log has two EVALUATE rows, but only one scored anything.

In UTC, on 2026-12-01:

| time | what happened | test data read? | anything scored? |
|---|---|---|---|
| 18:47 | code frozen, `crnn_plda` selected | — | — |
| 18:49 | notebook run in an old clone without `FROZEN.json`: download and evaluation **refused** by the freeze check | no | no |
| 18:53 | download stopped at its first file (Google Drive quota, an enrollment day, not the test day); `run_lockbox.py` logged EVALUATE, then **stopped**: no locked-test cache existed | no | no |
| 19:02–19:12 | downloads: enrollment and reference days, then all days through the Drive API, then the test day | files downloaded, not scored | no |
| 19:14 | **the one evaluation**: EVALUATE under the frozen commit `269e921` | yes | yes |
| 19:20–19:41 | RESULT rows for folds 0–4 (EER 7.34, 6.91, 6.68, 6.97, 7.17 %) | — | — |

No rerun was requested (`run_lockbox.py` refuses a second evaluation without `--rerun-reason`, which would be logged).
The analyses written afterwards (`analysis/analyze_lockbox.py`,
`analysis/analyze_ris_ranking.py`) read only the committed result files, not the test data.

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
of this subset were not saved. The direction of the effect is consistent: every learned system (all networks and
the LDA) accepts fewer genuine packets on the new transmitters than on ManyTx devices in 5 of 5 folds (`crnn_plda`:
9.6 to 21.8 % against 72.7 to 89.6 %). Only the non-ML comparator, which learns nothing from training devices, shows no
consistent gap (3 of 5). Its size is uncertain. We therefore claim only that the system must not be trusted for
unfamiliar hardware, not how much worse it is there.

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
* **Limits of the claims.** One building and one capture campaign. Static links. No test on other WiFi channels,
  where fingerprints are known to transfer poorly [9]. No adaptive attacker that knows the network.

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

* **Recorded independent rerun.** On 2026-12-02 an independent rerun with notebook 04 (fold 0, Colab T4, a fresh clone of commit `9164d87`, a new output folder) retrained all five networks from scratch (its training record and log are in the record). Nine of the ten systems reproduced the committed main EER bit for bit, because training is deterministic on the same GPU type and software, and `oracle_cos` came within 0.08 points. H1 holds and the pre-registered rule selects `crnn_plda` again. Verdict: main comparison reproduced, every system within tolerance (`results/reproduction/2026-12-02_Colab_Tesla_T4/report.md`).
  The recorded rerun covers fold 0 of the 5 development folds. Because training is deterministic on this GPU type and software (fold 0 reproduced bit for bit), the other folds run through the same code path. They have not been rerun, so the 5-fold means are not independently reproduced yet. Notebook 04 with `FOLDS = [0, 1, 2, 3, 4]` (about 3 hours) would do it.
* Every step is one script with a resumable Colab notebook (`README.md`). Every result file stores its configuration
  hash.
* A rerun is accepted if every candidate's main EER is within 0.5 points per fold and 0.3 points on the 5-fold mean,
  and the selection is unchanged. `scripts/compare_reproduction.py` checks this.
* The post-hoc analyses are `python analysis/analyze_lockbox.py` and `python analysis/analyze_ris_ranking.py`. They run on the committed result files only, with no GPU
  and no data.
* Who did what: `docs/contributions.md`.

## References

[1] K. Sankhe, M. Belgiovine, F. Zhou, S. Riyaz, S. Ioannidis, K. Chowdhury. ORACLE: Optimized Radio clAssification
through Convolutional neuraL nEtworks. IEEE INFOCOM 2019.
[2] S. Hanna, S. Karunaratne, D. Cabric. WiSig: A Large-Scale WiFi Signal Dataset for Receiver and Channel Agnostic RF
Fingerprinting. IEEE Access, 2022.
[3] T. Zhao, X. Wang, S. Mao. Cross-domain, Scalable, and Interpretable RF Device Fingerprinting. IEEE INFOCOM 2024,
pp. 2099–2108. DOI 10.1109/INFOCOM52122.2024.10621423.
[4] F. Yao et al. Cross-Receiver Open-Set Radio Frequency Fingerprinting via Structure-First Adaptation (CRODA-ST).
arXiv:2607.02567, 2026.
[5] Y. Pan, X. Wang, N. Cheng, W. Xu. Cross-Receiver Generalization for RF Fingerprint Identification via Feature
Disentanglement and Adversarial Training (DRIFT). arXiv:2510.09405, 2025.
[6] S. Ioffe. Probabilistic Linear Discriminant Analysis. ECCV 2006.
[7] J. Deng, J. Guo, N. Xue, S. Zafeiriou. ArcFace: Additive Angular Margin Loss for Deep Face Recognition. CVPR 2019.
[8] A. Al-Shawabka et al. Exposing the Fingerprint: Dissecting the Impact of the Wireless Channel on Radio
Fingerprinting. IEEE INFOCOM 2020.
[9] J. A. Gutierrez del Arroyo, B. J. Borghetti, M. A. Temple. Considerations for Radio Frequency Fingerprinting
across Multiple Frequency Channels. Sensors 22(6), 2111, 2022.
[10] H. Fu, Y. Sun, L. Peng, M. Liu. Channel-Resilient RF Fingerprint Identification Based on Nonlinear Features
With Memory Effect. IEEE Communications Letters, 2024. DOI 10.1109/LCOMM.2024.3364494.
[11] G. Shen, J. Zhang, A. Marshall, R. Woods, J. Cavallaro, L. Chen. Towards Receiver-Agnostic and Collaborative
Radio Frequency Fingerprint Identification. IEEE Transactions on Mobile Computing 23(7), 7618–7634, 2024.
[12] Y. Wang et al. Information Bottleneck-Driven Cross-Receiver RF Fingerprinting for Physical-Layer Security
(IB-RFF). IEEE Transactions on Information Forensics and Security, 2026.
[13] J. Ma, J. Zhang, G. Shen, L. Peng, A. Marshall. Towards Channel-Robust and Receiver-Independent Radio Frequency
Fingerprint Identification. arXiv:2512.12070, 2025.
[14] H. Han. What Does an RF Fingerprint Identify? A Cross-Corpus Evaluation of Hardware-Family-Associated and
Unit-Level Signal. arXiv:2611.14835, 2026.
[15] A. Solomonoff, W. M. Campbell, I. Boardman. Advances in Channel Compensation for SVM Speaker Recognition.
IEEE ICASSP 2005.
[16] S. AlHazbi, S. Sciancalepore, G. Oligeri. The Day-After-Tomorrow: On the Performance of Radio Fingerprinting over
Time. ACSAC 2023. arXiv:2305.05285.
