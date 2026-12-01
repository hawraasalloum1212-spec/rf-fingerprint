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

* **Development results:** `results/tables.md`, `results/summary.json` and `results/selection.json`, committed together
  with this section (`git log -1 -- results/tables.md` gives the commit). They aggregate the fold files of the runs with
  configuration hash `bd04531ea800` (code `ff25380`): 5 folds of `run_cv.py` and `run_attack.py`, 5 folds of
  `run_ris.py`, fold 0 of `run_edge.py` and `run_explain.py`, folds 0 to 2 of `run_train_ablation.py`.
* **Selected system** (`results/selection.json`, rule of section 4): **`crnn_plda`**: 2 CRNN networks (seeds 0 and 1,
  raw IQ + hardware branch), embeddings averaged, PLDA back-end, matched two-session templates, per-receiver quality
  check. Eligible: `crnn_cos` (18.6 % of the strongest copies accepted), `crnn_plda` (20.3 %), `fusion_cos` (26.4 %).
  Not eligible: `fusion_plda` (40.4 %), `spec_cos` (47.7 %), `spec_plda` (61.7 %). `crnn_plda` has the lowest main EER
  of the eligible systems; no simpler eligible system is within 0.3 points (`crnn_cos` is 0.87 points higher).
* **Its development numbers:** main EER (one packet) **4.43 ± 0.62 %** over folds (4.93, 3.32, 5.03, 4.23, 4.65); TAR at
  1 % FAR 87.4 %; FAR at the calibrated 1 % threshold 1.07 %; strongest copy accepted 20.3 % (13.6 to 23.4 % over folds).
  90 % device-bootstrap interval, mean over folds of each fold's interval: **3.66 to 6.61 %** (per fold: 3.78–7.08,
  3.35–5.39, 3.52–7.89, 3.57–5.99, 4.08–6.68). The bootstrap resamples claimed devices on the trials of the two week
  protocols pooled; its centre (5.0 %) is above the main EER, which averages the EERs of the two protocols, because
  pooling mixes the score scales of seen and unseen receivers. The main EER lies inside the interval.
* **H4 acceptance band for the locked test: 1.66 to 8.61 %** (the interval above widened by 2 points on each side).
  The statistic is the main EER of `crnn_plda` with one packet on the locked test, mean over the 5 fold runs of
  `run_lockbox.py`, with thresholds re-estimated at the new receivers as in section 5. Inside the band: H4 holds. Above
  8.61 %: the development folds over-fitted the ManyTx receivers and the claims are limited to them. Below 1.66 %: reported
  as suspicious and checked for leakage before it is reported as a result.
* **Locked-test size** (`lockbox/manifest.json`, from WiSig's packet counts only, written 2026-12-01): **16 receivers**
  outside ManyTx (11-10, 13-14, 19-19, 19-20, 2-19, 20-20, 23-1, 23-3, 23-5, 23-6, 23-7, 24-13, 24-16, 24-5, 24-6, 3-2),
  test day 2021_03_23. 24 transmitters of the full release are not in ManyTx; 23 are heard at 2 or more of these
  receivers and are split with seed 2026 into **11 claimed and 12 attackers** (20-10 is not used). Per fold: **26 claimed
  devices** (the fold's 15 unseen ManyTx devices + the 11) and **27 attackers** (15 + 12); claimed (device, receiver)
  links per fold 206, 201, 181, 205, 179. No receiver or transmitter of the locked test is in ManyTx (checked against the
  cache's schema). Download 16.6 GB, of which 4.21 GB is the locked test day.
* **Development outcome of H1 to H3** (recorded before the locked test, `results/tables.md`):
  * H1 supported: `crnn_plda` is lower than every comparator in 5 of 5 folds (hand-crafted LDA +5.36 points, ORACLE-style
    CNN +8.74, non-ML +9.39; paired t p ≤ 0.004).
  * H2 negative on security: `fusion_plda` is 0.21 points lower than `crnn_plda` (lower in 3 of 5 folds, p = 0.46, inside
    the fold spread) and accepts 40.4 % of the strongest copies, so the simpler CRNN is preferred. The fusion averages 4
    networks against 2, so even its small gain may partly be ensemble size.
  * H3 for `crnn_plda`: needed are the two-session templates (one session +3.08 points, pooled sessions +2.46, worse in
    5 of 5 folds), the quality check (none +1.75, 5 of 5) and PLDA (cosine +0.87, 5 of 5). Not shown to be needed: the
    per-receiver check against a global one (+0.30, worse in 2 of 5) and embedding averaging at 4 packets (score averaging
    is 0.22 points better, embedding averaging worse in 4 of 5). The smaller two-session template costs +0.12 (4 of 5).
* **Deviations from sections 1 to 5:** none in the data, protocol, candidates, selection rule or locked-test design.
  Changes made after the development results were seen, none of which changes a number or the selection:
  1. `scripts/report.py` was extended (edge, band-occlusion and one-vs-two-network tables, the EER among packets that
     pass the check in the RIS table, a note on the non-ML weight, two figures). `selection.json` is identical to the one
     written on Colab before the change. It also gained the locked-test table and the H4 check exactly as defined above,
     so that the interpretation of the locked test is part of the frozen code. Before the freeze, the whole locked-test path
     (freeze, assembly, `run_lockbox.py`, its rerun and tamper guards, this table) was run once on synthetic data in a
     separate copy; the freeze hash was changed to ignore generated files (`*.egg-info`, byte code, notebook checkpoints).
  2. Descriptive analyses added after the fact and not used for selection: one CRNN against two (from the training
     ablation's base arm), and the RIS EER among packets that pass the check.
  3. The non-ML comparator's weight, tuned on training devices as planned, was CFO only in all 5 folds; the `nonml` and
     `nonml_cfo_only` rows are therefore identical.
  4. The configuration hash includes the data and output folders, so a rerun with another `OUT_DIR` shows a different
     hash with identical settings; settings are compared by content (`configs/default.yaml`), not by hash.
