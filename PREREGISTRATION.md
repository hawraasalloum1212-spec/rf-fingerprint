# Pre-registration

This file fixes the question, the comparison, the decision rules and the locked test **before** the locked test is
opened. `scripts/freeze.py` hashes this file together with `src/`, `configs/` and `scripts/`; any later change closes the
locked test (`src/rffa/lockbox.py`). Sections 1 to 5 are written before any result of this repository exists. Section 6
is completed after the development results and before the freeze.

## 1. Question

Can a device-agnostic RF fingerprint verify a WiFi transmitter it has **never been trained on**, a **week after**
enrollment, at a **receiver that may be new**, and how much of that ability survives an attacker who copies the
claimed device's spectrum?

Two tracks answered parts of this with different pipelines (see `docs/research_problem.md`):

* Hawraa's track (CRNN on raw IQ + hardware measurements, PLDA, matched enrollment) reached about 3.6 % EER with
  4 packets and resisted the spectrum copy best (22.5 % accepted).
* Zahraa's track (spectrum CNN, quality check, CNN + CRNN average) reached 5.0 % EER with one packet, but its final
  average accepted 42 % of the strongest copies, and an independent re-implementation of the average in Hawraa's
  pipeline found no gain.

The open contradiction: **does fusing a spectrum network with the CRNN help, or does it only trade security for
accuracy?** The two tracks also used different trials, so their numbers cannot be compared directly. This repository
answers both on one protocol.

## 2. Hypotheses and what each outcome would mean

* **H1 (comparator).** The selected network system has a lower main EER than the best comparator (non-ML, LDA, ORACLE-
  style CNN) in at least 4 of 5 folds. *Negative result:* the fingerprint is simple enough for hand-made features and the
  networks add no value.
* **H2 (fusion).** The CNN + CRNN fusion lowers the main EER against the CRNN alone (paired over folds) **and** keeps the
  strongest copy attack under the bar. *Positive:* two inputs make different errors (Zahraa nb 66). *Negative on security
  only:* the fusion's gain is bought with spoofability, and the simpler CRNN is preferred. *Inconclusive:* the difference
  is inside the fold-to-fold spread; the simpler system is preferred.
* **H3 (design parts).** Each scoring part of the final design (matched templates, two sessions, embedding averaging,
  PLDA, the per-receiver quality check) lowers the main EER when added back, one at a time. A part that does not is
  reported as unnecessary.
* **H4 (generalization).** On the locked test, the selected system's main EER stays within the 90 % device-bootstrap
  interval of its development estimate widened by 2 points. *If not,* the development folds over-fitted the receiver set
  and the claims of this work are limited to the ManyTx receivers.

## 3. Data, units and protocol (fixed)

* Data: WiSig ManyTx, raw packets (`equalized = 0`), 150 transmitters, 18 receivers, 4 days.
* Unit of evaluation: the **device**. 5 device folds of 30 unseen devices; in each fold 15 are enrolled and claimed, 15
  are attackers that are never enrolled. 120 devices train. Uncertainty is reported over folds and by a device-level
  bootstrap.
* Days: 03_01 and 03_08 train; 03_15 enrollment (also training day for training devices); 03_23 week-later test day,
  never used for training, templates, thresholds, centering or selection of epochs.
* Receivers: 4 held-out receivers (14-7, 19-2, 20-1, 3-19) never trained on.
* Templates: at the verifying receiver, first 10 packets of 03_15 + first 10 of 03_08. The first 20 packets of every
  03_15 cell and first 10 of every 03_08 cell are reserved and never used as queries.
* Thresholds: from calibration impostors only (training devices on 03_15 claiming the claimed devices).
* Epochs: chosen on validation devices and receivers held out of the training fold (stage 1), never on test trials.
* **Main number:** EER with one packet, mean of the two week-later protocols (seen receivers, unseen receivers), with the
  per-receiver quality check (failing packets are sent again). Also reported: TAR at 1 % and 0.1 % FAR, FAR at the
  calibrated 1 % threshold, look-alike FAR, coverage, 4-packet results.

## 4. Selection rule (applied by `scripts/report.py`)

Candidates: `crnn_cos`, `crnn_plda`, `spec_cos`, `spec_plda`, `fusion_cos`, `fusion_plda` (each with 2 seeds).

1. A candidate is **eligible** if the strongest spectrum-copy attack (shift + exact filter, or shift + band filter) is
   accepted at most **30 %** of the time at its calibrated 1 % FAR threshold (mean over folds and week protocols).
2. Among eligible candidates the one with the lowest main EER (one packet) is the best.
3. An eligible candidate with fewer networks / a simpler back-end (order: cos < plda < fusion) whose main EER is within
   **0.3 points** of the best is selected instead.
4. If no candidate is eligible, this is reported as a negative security result, and the lowest-EER candidate is carried
   to the locked test.

The selection uses development folds only. The locked test does not take part in it.

## 5. The locked test (fixed)

* Source: the full WiSig release (174 transmitters, 41 receivers). Test day 2021_03_23 at receivers **outside**
  ManyTx: no notebook of either track ever downloaded a test-day file of those receivers.
* Claimed devices: each fold's 15 unseen ManyTx devices plus half of the usable transmitters that are not in ManyTx at
  all (fixed seed 2026, `lockbox/manifest.json`). Attackers: the fold's 15 attackers plus the other half.
* Reused unchanged from development: networks, PLDA, non-ML weight, LDA, quality-check rate, decision rule.
  Re-estimated label-free at the new receivers: receiver means and quality-check references (known devices' traffic),
  thresholds (known-device calibration impostors). The development thresholds are also applied as a secondary result.
* One run. A rerun requires `--rerun-reason`, is logged in `lockbox/ACCESS_LOG.md` and must be reported.
* Primary result: the selected system's EER (one packet) with its bootstrap interval, H4, and its spectrum-copy
  acceptance. All other systems are secondary.

## 6. Completed after the development results, before the freeze

* Development results file: `results/tables.md` — TO FILL (commit hash)
* Selected system (from `results/selection.json`): TO FILL
* Its development main EER and 90 % device-bootstrap interval: TO FILL
* H4 acceptance band for the locked test (interval widened by 2 points): TO FILL
* Locked-test size from `lockbox/manifest.json` (receivers, claimed devices, attackers): TO FILL
* Any deviation from sections 1 to 5, with its reason: TO FILL (write "none" if none)
