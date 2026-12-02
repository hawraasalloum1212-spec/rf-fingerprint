# Pre-registration of the second study: scoring back-ends for never-seen hardware

This file fixes the question, the hypotheses, the selection rule and the test of the second study **before** its test is
scored. `scripts/study2_freeze.py` hashes this file together with `src/`, `configs/`, `scripts/`, the first
preregistration and the development choice (`results/study2/dev/choice.json`) into `lockbox/study2/FROZEN.json`; any
later change closes the test (`src/rffa/lockbox.py`). Sections 1 to 5 are written before any result of this study
exists. Section 6 is completed after the development phase and before the freeze.

The first study (`PREREGISTRATION.md`, `lockbox/FROZEN.json`) is finished and is not changed by
this one. The code changes of this study close the first study's freeze check on purpose. Its frozen state stays
available at commit `269e921`.

## 1. Question

The first locked test met its pre-registered criterion (H4: EER 7.01 %, inside the band), but an analysis written after
it (`results/lockbox_analysis.md`) found that the selected system, `crnn_plda`, accepted only **13.1 %** of genuine
packets of the 11 transmitters outside ManyTx at 1 % FAR, against 81.2 % for ManyTx devices at the same new receivers.
On those transmitters, PLDA was worse than plain cosine scoring for every network (`crnn_cos`: 38.4 %).

**Which scoring back-end should verify hardware the networks never saw: the frozen PLDA, plain cosine, the CNN + CRNN
cosine fusion, or a PLDA moved towards the enrolled devices? And does the choice stay under the copy-attack bar?**

The networks are not changed. Only the back-end, the step after the embedding, is compared.

## 2. What is fresh in this test, and what is not

* **Fresh:** the 12 test transmitters (`new_attackers` in `lockbox/manifest.json`: 10-20, 11-14, 13-8, 15-15, 17-20,
  18-19, 19-15, 2-18, 2-2, 20-11, 3-3, 7-1). In the first locked test they were only impostors: never enrolled, and no
  genuine trial of theirs was ever scored. Their acceptance as claimed devices is unknown.
* **Not fresh:**
  * their test-day packets passed through the networks once, as impostor queries;
  * the 16 receivers and the test day 2021_03_23 are those of the first locked test;
  * the hypotheses were formed from the first locked test, on the 11 other transmitters outside ManyTx;
  * the ManyTx part (each fold's 15 claimed and 15 attacker devices) is the same as in the first locked test.
* The 24th transmitter outside ManyTx (20-10) is not usable (heard at fewer than 2 receivers) and stays unused. WiSig
  holds no other hardware outside ManyTx. This is the freshest test the dataset allows. It is a replication on new
  devices, not a new campaign.

## 3. Hypotheses and what each outcome would mean

The statistic is **TAR at 1 % FAR on the never-seen group**: trials whose claimed device is one of the 12 test
transmitters, read from that group's own ROC (the definition behind the 13.1 % above). Mean over the 5 fold runs.
Uncertainty is a **device bootstrap over the 12 test transmitters** (1000 resamples, all trials claiming a device move
together, the same resample in every fold and for every system, so differences are paired). Fold counts are reported
but are not evidence: the 12 transmitters are the same in every fold.

* **H5 (replication).** `crnn_cos` has a higher TAR than `crnn_plda` on the never-seen group, and the 90 % bootstrap
  interval of the difference lies above 0. *If not:* the PLDA failure of the first locked test was specific to its 11
  transmitters, and the first study's recommendation stands unchanged.
* **H6 (adaptation).** `crnn_plda_adapt` has a higher TAR than `crnn_cos` on the never-seen group, interval above 0.
  *If not:* a few enrolled devices are not enough to fix the PLDA, and cosine is the simpler answer.
* **H7 (no harm on known hardware).** `crnn_plda_adapt` loses at most 2 points of TAR at 1 % FAR on the ManyTx group
  against `crnn_plda` (fold mean). *If not:* adaptation trades known-hardware accuracy for new-hardware accuracy.
* **H8 (security).** The selected system accepts at most 30 % of the strongest spectrum copies of never-seen hardware at
  its calibrated 1 % FAR threshold. *If not:* the system must not be used for new hardware at all, whatever its accuracy.

If development drops `crnn_plda_adapt` (section 5), H6 and H7 are reported as not tested.

## 4. Selection rule (applied by `scripts/study2_report.py`)

Candidates: `crnn_cos`, `crnn_plda`, `crnn_plda_adapt` (unless dropped), `fusion_cos`. Simplicity order:
`crnn_cos` < `crnn_plda` < `crnn_plda_adapt` < `fusion_cos` (4 networks).

1. **Eligible** if the strongest copy (shift + exact filter, or shift + band filter) is accepted at most **30 %** of the
   time at the candidate's calibrated 1 % FAR threshold, both over all claimed devices and over the never-seen group
   (mean over folds), **and** its ManyTx-group TAR at 1 % FAR is at most **2 points** below that of `crnn_plda`.
2. Among eligible candidates, the highest never-seen-group TAR at 1 % FAR is the best.
3. An eligible candidate that is simpler and within **2 points** of the best is selected instead.
4. If no candidate is eligible, this is reported as a negative security result and no system is recommended for
   never-seen hardware.

## 5. Data, roles, protocol and the development phase (fixed)

* **Data:** the first locked test's cache (16 receivers outside ManyTx, days 2021_03_01 to 03_23, `per_link` 50).
  Nothing is downloaded again.
* **Networks, quality check, templates, thresholds:** exactly as in the first locked test. These are the fold's frozen
  networks from `run_cv.py`, two-session templates at the verifying receiver, the per-receiver quality check with "ask
  again", and thresholds from known-device calibration impostors at the new receivers. Receiver means and quality-check
  references are re-estimated from known devices' traffic. One packet per decision.
* **Roles** (`src/rffa/study2.py`):

  | phase | claimed | attackers | never-seen group |
  |---|---|---|---|
  | development | fold's 15 ManyTx + the 11 development transmitters | fold's 15 ManyTx attackers | the 11 (`new_claimed`) |
  | test | fold's 15 ManyTx + the 12 test transmitters | fold's 15 ManyTx attackers + the 11 | the 12 (`new_attackers`) |

  In development, no packet of a test transmitter is embedded or scored (`study2_run.make_plan` asserts it, and
  `tests/test_study2.py` checks it).
* **Adapted PLDA** (`backend.PLDA.fit_adapted`). The LDA projection is the frozen one, learned on the fold's training
  devices. In the projected, length-normalised space, the mean, the within-device scatter and the between-device
  scatter are interpolated:

  `statistic = (1 − α) · training devices + α · enrolled devices`

  The enrolled-device statistics come only from the **enrollment packets** of the claimed devices (the two-session
  template packets, days 03_15 and 03_08, one class per device). An operator holds these after enrollment. α = 0 is
  exactly `crnn_plda`.
* **Development phase** (`scripts/study2_develop.py`, before the freeze). The weights α ∈ {0.25, 0.5, 0.75, 1.0} are
  scored with the copy attack on the development roles. The chosen weight has the highest never-seen-group TAR at 1 %
  FAR (fold mean), among weights whose ManyTx-group TAR is at most 2 points below `crnn_plda` and whose strongest copy
  is at most 30 % (overall and never-seen). Ties go to the smaller weight. If no weight qualifies, `crnn_plda_adapt`
  is dropped. The choice is written to `results/study2/dev/choice.json`, copied into `configs/study2.yaml`, and frozen.
* **Test** (`scripts/study2_test.py`, after the freeze, once): every candidate on the test roles, with the copy attack
  on every candidate. Trial seeds differ from the first locked test and from development. A rerun needs
  `--rerun-reason` and is logged in `lockbox/study2/ACCESS_LOG.md`.
* **Also reported, not used for the decision:** EER and TAR at the calibrated threshold per group, FAR at the
  calibrated threshold, and per-fold values.

## 6. Completed after the development phase, before the freeze

* **Development results:** TO FILL (`results/study2/dev_report.md`: TAR at 1 % FAR on the 11 development transmitters
  and on the ManyTx group for every candidate and weight, copy acceptance).
* **Chosen weight:** TO FILL (`results/study2/dev/choice.json`, also set as `study2.alpha` in `configs/study2.yaml`).
* **Deviations from sections 1 to 5:** TO FILL (none expected).
