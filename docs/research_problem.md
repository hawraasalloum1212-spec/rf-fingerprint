# Research problem, prior work and the gap

## Who needs the answer

RF fingerprinting authenticates a wireless device by the imperfections of its transmitter hardware (carrier frequency
offset, IQ imbalance, power-amplifier nonlinearity, filter shape) rather than by a key that can be stolen. The community
that needs the answer is wireless-security research (IEEE/ACM venues such as ACM WiSec, IEEE TIFS, IEEE INFOCOM
workshops) and network operators considering fingerprinting as a second factor next to cryptography.

## The evidence: published accuracy collapses when the test moves towards deployment

Each row is a published result, the condition it was measured under, and what the same or a later study measured
when that condition was moved towards how an access point would use the fingerprint. Every number was checked against
the paper's text (2026-12-02); figure-only values are not used. Bracketed numbers are the references of
`docs/paper.md`.

| published result | measured under | when the condition moves towards deployment | source |
|---|---|---|---|
| ">99 %" device classification of 16 USRP X310 radios | static channel, same setting, closed set | KNN, CNN and LSTM models above 90 % in the source domain reach "only about 7 %" on ORACLE at other distances. Our reproduction gives 6 to 9 % (Zahraa nb 02–03). | Sankhe 2019 [1]; Zhao 2024 [3] |
| CNN fingerprints of 20 devices with identical RF circuitry | one channel condition, train and test on the same day | the wireless channel drops accuracy "from 85 % to 9 %" (their testbed) and "from 30 % to 17 %" (DARPA data). A CNN trained on one day "is not able to generalize" to another day. | Al-Shawabka 2020 [8] |
| near-perfect identification of 8 IEEE 802.15.4 devices (MCC > 0.9) | the frequency channel used in training | MCC < 0.05, a random guess, on the other of 15 channels | Gutierrez del Arroyo 2022 [9] |
| identification of USRP X310 transmitters | training and test collected without power-cycling the devices | accuracy about 1 without power-cycling, about 0.5 when the devices are power-cycled between training and test (preprocessing recovers about 0.85) | AlHazbi 2023 [16] |
| WiSig: 10 transmitters, 99 % accuracy | trained and tested at the same receiver | "a drop in accuracy from 99 % to less than 33 %" at 5 unseen receivers when one receiver is used for training. Across days "the accuracy drops" (no number given). On ManyTx, 150 transmitters reach "about 53 %" even with matched conditions. A probe reads the receiver at 87.7 % but the transmitter across receivers at 8.7 % (Hawraa nb 02). | Hanna 2022 [2] |
| open-set rejection across receivers on WiSig ManyTx (CRODA-ST): known-class accuracy 0.909, OSCR 0.958 | the model is adapted with labelled enrollment samples of the same known transmitters seen in training; the threshold is calibrated on the source receiver | across days the method's own OSCR falls, for example 0.775 → 0.742 with 2 labelled and 6 unlabelled target samples (its Table 6). It never tests transmitters absent from training as claimed devices. | Yao 2026 [4] |
| receiver-robust training (DRIFT, IB-RFF) | transmitters seen in training (as their published descriptions state) | no result for devices never seen in training, verified a week later with fixed thresholds | Pan 2025 [5]; Wang 2026 [12] |

**The gap.** Every published accuracy above was measured under at least one condition a deployed access point does not
have: the same session, the same channel, the same receiver, or devices seen in training. Each time a study moved that condition towards real use, the number collapsed (99 % → about 7 %, 85 % → 9 %,
MCC 0.9 → 0.05, 99 % → under 33 %, about 1 → about 0.5) or was not measured at all. The closest open-set work degrades
across days even with labelled adaptation at the target receiver. No study measures the combination that deployment
requires: devices never seen in training, verified a week after enrollment, at a receiver that may be new, with a
threshold fixed in advance, and against an attacker who copies the device.

**The research decision that depends on it.** A network operator deciding whether RF fingerprinting can serve as a
second authentication factor, and which system to deploy, cannot use any of these numbers. They answer a different
question. The decision needs an open-set, time-gapped, fixed-threshold test with a spoofing attacker, which is the
test this study runs. The two tracks of this project are a concrete instance of that decision going wrong without it.
Two reasonable pipelines reached opposite conclusions on the deployment choice (fuse a spectrum CNN or not, see below),
because each measured under its own conditions.

## What prior work leaves open

* **Closed-set, same-session numbers overstate the ability.** ORACLE (Sankhe et al., INFOCOM 2019) identifies 16 USRP
  radios well at the distance it was trained on. Our reproduction (Zahraa nb 02, 03) confirms it, and shows chance level
  (6 to 9 %) at another distance, matching Zhao et al. (INFOCOM 2024, about 7 %).
* **The receiver is a stronger shortcut than the transmitter.** On WiSig ManyTx a tree probe on hand features reads the
  receiver at 87.7 % but the device across receivers at only 8.7 % (Hawraa nb 02). WiSig (Hanna et al., 2022) was built
  to expose exactly this.
* **Published WiSig results are not open-set, multi-session verification.** CRODA-ST (Yao et al., 2026) is open-set,
  but its known classes were seen in training and it adapts the model to the target receiver with labelled enrollment
  packets. DRIFT (Pan et al., 2025) adds a receiver adversary, and IB-RFF (Wang et al., IEEE TIFS 2026) an information
  bottleneck. Both identify transmitters seen in training. None reports a week-later test of devices the network never saw, at new receivers, with thresholds
  fixed in advance, nor the effect of a spectrum-copy attacker on the chosen design.

**Why CRODA-ST and DRIFT are not rerun as comparators** (full argument in `docs/paper.md`, section 5). Both CRODA-ST
and our system use labelled enrollment packets at the verifying receiver. Ours uses them only as templates; the
networks and the PLDA never change after training. CRODA-ST uses them to adapt the model. A fair comparison would need
a new protocol in which both get the same enrollment packets, the claimed devices are new and the test is a week later.
We did not build it, so CRODA-ST remains untested in our setting. CRODA-ST has no public implementation: neither the paper nor any repository we could find provides code (checked 2026-12-03). Reimplementing it from the description alone would give a baseline whose faithfulness we could not verify, and a weakened version of a competitor is not a fair comparator. We therefore tested its mechanism as a controlled substitute instead (below), and state what that substitute leaves out. DRIFT's key component, a receiver adversary trained by gradient reversal, was tested as a controlled
substitute (Zahraa nb 60): the receiver probe was already near chance without it (13.6 % against 10 % chance) and the
adversary did not lower the EER. The strongest comparators actually run are the two tracks' own best systems on
identical trials, plus a non-ML CFO rule, a hand-crafted LDA and an ORACLE-style CNN.

## The documented contradiction this work resolves

| | Hawraa's track | Zahraa's track |
|---|---|---|
| best system | 2 CRNN (IQ + hardware branch), matched two-session templates, embedding averaging, PLDA, per-receiver quality check | average of a spectrum CNN and a CRNN (standardised margins), quality check |
| headline | EER 3.6 % with 4 packets (nb 27); 4.7 % with one packet on judged decisions (nb 28) | EER 5.0 % with one packet (nb 65) |
| strongest copy attack accepted | 22.5 % (nb 30) | 42.1 % for the fusion, 23.6 % for the CRNN alone (nb 65) |
| fusion of spectrum CNN + CRNN | no gain (nb 26: EER 0.0610 vs 0.0612) | gain (6.1 % → 5.0 %, 6 of 6 folds) |

The two pipelines used different folds, trials, templates and thresholds, so neither table can settle which design is
better. The research decision that depends on it: *which system should be deployed, and is a fusion worth its security
cost?* This repository measures both on one protocol (`PREREGISTRATION.md`) and confirms the choice on a locked test.

## Approved constraint

The approved project is RIS-assisted authentication. An RIS changes the channel between the device and the receiver.
The constraint is measured (`scripts/run_ris.py`): does an uncontrolled RIS hurt, and does an adaptive RIS help when the
link is weak (Zahraa nb 68 found: at 0 dB the adaptive RIS lowered the EER from 38.4 % to 28.2 %, and a random
configuration was worse than none)? A second operating limit is the hardware of an access point (`scripts/run_edge.py`).
