# Known issues and corrections

This file comes from a review of the whole code base on 2026-12-02. That review found **no defect that changes a
committed number, the selection (`crnn_plda`) or the H4 verdict**, and no leakage of the test day, unseen devices,
held-out receivers or reserved packets. The headline numbers in `README.md` and `docs/paper.md` match the result files.

The code was **not** changed. `src/`, `configs/`, `scripts/` and `PREREGISTRATION.md` are hashed in
`lockbox/FROZEN.json`, and any edit would close the locked test's freeze check. The issues below are documented
instead. Fixing them belongs to a future, separately frozen version.

## 1. Corrections made to documents

| document | what was wrong | correction |
|---|---|---|
| `results/lockbox_analysis.md`, section A | "Of the 9 systems, the PLDA ones lose the most TAR" is contradicted by its own table. `spec_plda` loses 21.2 points, about as much as `spec_cos` (21.3) and less than `lda_cos` (23.6). | Now says the two CRNN-based PLDA systems lose the most (`crnn_plda` −31.8, `fusion_plda` −28.4). |
| `results/lockbox_analysis.md`, section D | The "FAR at dev. threshold" rows compare `fusion_cos` and `crnn_plda` unfairly. At the locked receivers, `evaluate()` re-standardises fusion scores with the locked calibration impostors before the development threshold is applied (`src/rffa/evaluate.py`, `set_stats`). The single-family `crnn_plda` gets no such step. | A note marks these two rows as indicative only. |
| `results/ris_ranking.md`, `docs/paper.md` §8, `docs/model_card.md` | The RIS ranking left out the four "shape only" conditions. `shape, 10 dB` is the clearest reversal in the data: `fusion_cos` 12.13 % against `crnn_plda` 13.04 %, lower in 5 of 5 folds. | Rows added, computed from `results/summary.json` with the script's own formulas. The conclusion is unchanged, because the clean and 20 dB rows favour `crnn_plda`. |
| `results/ris_ranking.md`, `docs/paper.md` §8 | The two RIS EER columns were described as the same statistic. See issue 2 below. | Both are now described as they are computed. |
| ± 0.62 in `PREREGISTRATION.md` §6 and `results/tables.md`, ± 0.70 in `README.md` and `docs/paper.md` | Not an error. 0.62 is the population sd (ddof 0, `scripts/report.py`), 0.70 the sample sd (ddof 1) of the same five fold values. | A note is added in `docs/paper.md` §6. The frozen files are left as they are. |

**Generators updated.** These corrections are made in `analysis/analyze_lockbox.py` and
`analysis/analyze_ris_ranking.py`, which are outside the frozen code, and both reports were regenerated from them:

* The ranking sentence in section A is now computed from its own table, so it cannot contradict it again.
* The RIS ranking now shows every condition of `run_ris.py`. That includes `random, 0dB`, which was also missing: there
  `crnn_cos` is lowest and no packet passes the check.

No number in either report changed. The JSON outputs only gained entries.

## 2. How the RIS numbers are computed

`scripts/run_ris.py` evaluates every RIS condition with the quality check off (`evaluate(..., "none", None)`). Thresholds
and calibration are therefore those of the ungated system. The "packets that pass" EER keeps only trials whose single
drawn packet passes the check. A failing packet is dropped, not replaced by another passing packet of the same link as in
the main evaluation. That EER also pools the two week-later protocols, while the "all packets" EER averages them.

The note in `results/tables.md` (RIS section) says failing packets "are sent again". That describes what a deployment
would do, not what the code measures. The relative effects of the RIS conditions are unaffected, because every
condition is computed the same way. The absolute RIS values cannot be compared with the main table's 4.43 %.

## 3. Limits of the locked-test guard (`src/rffa/lockbox.py`, `scripts/run_lockbox.py`)

None of these was exploited. Every file in question currently matches the freeze: we checked `tree_hash()` against
`lockbox/FROZEN.json`, and `lockbox/manifest.json` against the recorded hash.

* **Two inputs are recorded at the freeze but not checked afterwards.** `verify_freeze()` compares only the hashed
  code. It does not check `results/selection.json`, which decides the primary system and is read at evaluation time,
  nor the manifest hash that `freeze()` records. The trained networks and cached embeddings on Google Drive are not
  hashed either.
* **The rerun guard sees only the local clone.** It looks for `results/lockbox/fold*.json` there. It does not look at
  the copy on Drive or at the EVALUATE rows of the access log. The log shows that one evaluation was scored
  (`docs/paper.md` §9).
* **The access log is append-only by convention, not by mechanism.** It is not hashed. Hand-copied rows are marked
  as such in the log.
* **The `git_commit` in `FROZEN.json` is the HEAD before the freeze commit**, not the freeze commit itself.

## 4. Latent code issues (no effect on the committed results)

* **The recorded epoch is wrong.** The refit CRNN records `best_epoch = 8` (the configured maximum), not the epoch
  that was used (`src/rffa/train.py`). Training does stop at the epoch chosen in stage 1. The chosen epoch is stored
  under `meta["stage1"]["best_epoch"]`. The `best_epoch` values in `results/summary.json` (training ablation) are
  therefore all 8 and carry no information.
* **Stage-1 epoch selection centres embeddings on a biased sample.** It uses the first 300 reference packets per
  receiver (`src/rffa/pipeline.py`). Because the cache is sorted by transmitter, these come from the lowest-numbered
  training devices only, not a random sample. Test time uses all 2000. This affects which epoch is chosen, not the
  separation of test data.
* **The quality check fails open at thin receivers.** It lets every packet through at a receiver with fewer than 50
  reference packets (`src/rffa/quality.py`). Every receiver used here has far more, so it did not trigger.
* **Caches are not tied to the configuration.** Cached networks (`.pt`) and embeddings (`.npz`) on Drive are reused by
  file name only. A stale file from another configuration would be used silently. All committed results come from one
  configuration (hash `bd04531ea800`, `PREREGISTRATION.md` §6).
* **In the locked-test attack, a fusion primary would use m = 4 calibration statistics** (`scripts/run_lockbox.py`).
  This had no effect, because the primary `crnn_plda` is a single family.
* **The edge comparison's 32-bit baseline is not a CPU fp32 run.** It reuses the GPU embeddings, computed under fp16
  autocast. The reported change is at most 0.06 points either way.
* **`metrics.eer` interpolates only towards the next ROC point.** The error is at most half a ROC step, about 1e-4 at
  these trial counts.
* **Some tests check less than their names say.** The TGn test does not check power. The leakage test does not check
  thresholds, calibration or look-alike trials for the test day; `check_plan` guards only the templates.

## 5. Reproduction path (fixed 2026-12-02, outside the frozen code)

* **The README's tag `lockbox-freeze` did not exist.** It now points to `2cfb88c`, the first commit that contains
  `lockbox/FROZEN.json`; `verify_freeze()` passes there. The commit recorded inside `FROZEN.json` (`269e921`) has the same
  hashed code, but not the freeze record itself, so the check cannot pass at that commit.
* **`scripts/compare_reproduction.py` was incomplete.** Its docstring promises a selection check that it does not
  perform. It also skips a system missing from the rerun without saying so, and it writes its report to Google Drive
  only. It is frozen with the locked test. `analysis/check_reproduction.py` replaces it for reviewers:
  * a missing system is a failure;
  * the selection rule is re-applied to the rerun, and H1 and H2 are re-checked;
  * the committed results are read from git, not from the possibly overwritten working file;
  * the report, with the rerun's environment, is written to `results/reproduction/`.
  Reviewers run it from `notebooks/04_reproduction_check.ipynb` (1 to 2 hours, one or two folds with the copy attack).
* **Training turned out to be deterministic.** Notebook 04, run from a new, empty output folder whose training log
  shows all five networks trained from scratch, reproduced every CRNN- and spectrum-based EER of fold 0 bit for bit
  (Colab T4, PyTorch 2.14). Only the ORACLE-style CNN varies (+0.26 and +0.58 points in two runs). An earlier version
  of the checker treated bit-identical values as proof that networks had been reused. That rule was wrong and has been
  replaced. Retraining is now confirmed from the training record that notebook 04 writes (`trained_networks.txt` and the
  training log, copied into the record folder).
* **The tolerance was justified only by an anecdote.** `results/reproduction/tolerance.md` now sets it against the gaps
  the conclusions rest on.

## 6. Design notes (not defects)

* **Calibration impostors are training data.** They are training devices on the enrollment day, so the network has
  seen them. This is as pre-registered, but it may make the calibrated thresholds optimistic. The locked test's FAR
  of 1.89 % at the 1 % threshold is consistent with that.
* **The H4 band and the H4 statistic differ.** The band comes from a bootstrap that pools both protocols, while the
  statistic averages the two protocol EERs. This is already disclosed in `PREREGISTRATION.md` §6, and it does not
  change the verdict.
