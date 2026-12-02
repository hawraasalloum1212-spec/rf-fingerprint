# Research problem, prior work and the gap

## Who needs the answer

RF fingerprinting authenticates a wireless device by the imperfections of its transmitter hardware (carrier frequency
offset, IQ imbalance, power-amplifier nonlinearity, filter shape) rather than by a key that can be stolen. The community
that needs the answer is wireless-security research (IEEE/ACM venues such as ACM WiSec, IEEE TIFS, IEEE INFOCOM
workshops) and network operators considering fingerprinting as a second factor next to cryptography.

## What prior work leaves open

* **Closed-set, same-session numbers overstate the ability.** ORACLE (Sankhe et al., INFOCOM 2019) identifies 16 USRP
  radios well at the distance it was trained on. Our reproduction (Zahraa nb 02, 03) confirms it, and shows chance level
  (6 to 9 %) at another distance, matching Zhao et al. (INFOCOM 2024, about 7 %).
* **The receiver is a stronger shortcut than the transmitter.** On WiSig ManyTx a tree probe on hand features reads the
  receiver at 87.7 % but the device across receivers at only 8.7 % (Hawraa nb 02). WiSig (Hanna et al., 2022) was built
  to expose exactly this.
* **Published WiSig results are not open-set, multi-session verification.** CRODA-ST (Yao et al., 2026) adapts to one
  target receiver with labelled packets and tests on the same day; DRIFT (2025) and a 2024 domain-adaptation paper add a
  receiver adversary. None reports a week-later test of devices the network never saw, at new receivers, with thresholds
  fixed in advance, nor the effect of a spectrum-copy attacker on the chosen design.

**Why CRODA-ST and DRIFT are not rerun as comparators** (full argument in `docs/paper.md`, section 5). CRODA-ST adapts
with labelled packets from the target receiver and tests on the same day. Our protocol has no labels at the point of
use (unseen devices, possibly new receivers, a week later), so it could only be run with information our system is
denied. DRIFT's key component, a receiver adversary trained by gradient reversal, was tested as a controlled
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
