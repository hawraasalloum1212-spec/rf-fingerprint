# Open-set RF fingerprint authentication on WiSig

**Can a WiFi access point tell a device it has never been trained on from an impostor, a week after enrollment, at a
receiver it may never have seen, and does that survive an attacker who copies the device's spectrum?**

This repository merges two project tracks into one pipeline and evaluates it on a **locked test set** that no part of
the development ever read:

| from Hawraa's track (30 notebooks) | from Zahraa's track (68 notebooks) |
|---|---|
| CRNN on raw IQ + 94 hardware measurements, ArcFace + receiver-matched contrastive loss, TGn channel augmentation | spectrum CNN with a cross-day contrastive loss, multipath augmentation |
| templates at the verifying receiver from two sessions, embedding averaging, PLDA back-end | packet quality check ("ask again"), CNN + CRNN fusion |
| calibrated thresholds from impostors only, device-level bootstrap, 5 device folds | non-ML baseline (CFO + spectrum template), copy attack, RIS emulation, 8-bit edge model |

The two tracks disagree on one consequential point: Zahraa's fusion of the spectrum CNN with the CRNN lowered the EER
(6.1 % → 5.0 %) but accepted 42 % of copied packets, against 22.5 % for Hawraa's CRNN system, and Hawraa's own test of
the same fusion found no gain. Here both are scored on identical trials and a **pre-registered rule** (accuracy under a
security bar) decides. See [`PREREGISTRATION.md`](PREREGISTRATION.md).

## Results

Full write-up: [`docs/paper.md`](docs/paper.md). IEEE-format report of all three tracks (WiSig and ORACLE):
[`RF_Fingerprint_Authentication_IEEE_Report.pdf`](RF_Fingerprint_Authentication_IEEE_Report.pdf). Slides:
[`RF_Fingerprint_Authentication_presentation.pptx`](RF_Fingerprint_Authentication_presentation.pptx). Tables: [`results/tables.md`](results/tables.md) (development, 5 device
folds) and [`results/lockbox_analysis.md`](results/lockbox_analysis.md) (locked test, analysed after it was run). Numbers
are one packet, mean ± sample sd over folds; TAR = genuine packets accepted at 1 % FAR.

| | development (ManyTx, week later) | locked test (16 new receivers, run once) |
|---|---|---|
| selected system (pre-registered rule) | `crnn_plda`: 2 CRNNs, PLDA, two-session templates, quality check | same, unchanged |
| EER | **4.43 ± 0.70 %** | **7.01 ± 0.25 %**, inside the pre-registered band 1.66–8.61 % → **H4 holds** |
| TAR, all claimed devices | 87.4 % | 55.5 % |
| TAR, devices from the development collection | 87.4 % | 81.2 % |
| TAR, 11 never-seen transmitters | — | **13.1 %** |
| strongest spectrum copy accepted | 20.3 % | 12.6 % |
| best comparator (LDA / ORACLE-style CNN / non-ML CFO) | 9.79 / 13.17 / 13.82 % EER, all worse in 5 of 5 folds (**H1 supported**) | 12.81 / 14.50 / 15.88 % |

* **H2, fusion:** the CNN + CRNN fusion is not significantly more accurate (−0.21 points, p = 0.46) and accepts twice as
  many copied packets (40.4 % vs 20.3 %). The simpler CRNN system is kept, which resolves the disagreement between the tracks.
* **H3, design parts:** two-session templates (+3.1 points without), the quality check (+1.8), PLDA (+0.9) and the
  hardware branch (+1.8) are needed. The per-receiver check, TGn augmentation and a second network add little.
* **Locked test:** the system works at new receivers for the kind of devices it was developed on, but **not for
  hardware it never saw**. On those devices the PLDA layer does worse than plain cosine scoring for every network
  (`results/lockbox_analysis.md`, section C). A post-hoc run shows `fusion_cos` doing better there. The selection is
  not changed on test data, and its security on new hardware is untested.
* **Constraint (RIS):** usable at 20 dB SNR, or at 10 dB only with an adaptive RIS configuration. At 0 dB the quality
  check refuses every packet. 8-bit edge models keep the accuracy (±0.06 points).
* **Recommendation:** a second factor for known hardware populations, never the only factor, and a human
  decision for unfamiliar devices. Conditions of use: [`docs/model_card.md`](docs/model_card.md).
* **Code review (2026-12-02):** no defect changes a committed number, the selection or H4. Corrections to the
  post-hoc reports, the limits of the locked-test guard and latent code issues are listed in
  [`docs/known_issues.md`](docs/known_issues.md).

## Third track: distance-robust authentication on ORACLE (Aya Oueidat)

[`oracle/`](oracle/README.md) is a separate study, with its own pipeline, report ([`oracle/docs/report.pdf`](oracle/docs/report.pdf))
and results. It asks the same kind of question on a different dataset and a different nuisance. **Can a receiver
verify a claimed transmitter at a distance it never saw?** It uses ORACLE, with 16 USRP radios recorded at 2 to 62 ft.

| | WiSig study (this README) | ORACLE study (`oracle/`) |
|---|---|---|
| nuisance | receiver and time (a week later) | distance between transmitter and receiver |
| method | learned embeddings (CRNN, PLDA) on raw IQ | an 802.11a receiver that removes the channel, then 11 hand-defined hardware traits |
| final test | locked test at 16 new receivers, run once | final test on samples never processed before (stage Z2), run once |
| spoofing | spectrum copy: 20.3 % accepted (development) | trait copy (CFO + IQ + LO): 24.3 % accepted (stage E13) |

Headline results, as reported in [`oracle/README.md`](oracle/README.md) (stage names point to the tables in
`oracle/results/paper/`):
* **The traits belong to the radio, not to the distance.** The share of trait variance explained by the radio (ICC)
  is 0.997 for the CFO, 0.905 for IQ imbalance and 0.903 for LO leakage (`icc`).
* **Final test (Z2):** 87.1 % genuine acceptance, 0.25 % of strangers accepted.
* **New radio enrolled from one recording without retraining (E11):** 84.0 %, against 85.3 % for radios seen in
  training.

**How the two studies fit together.**
* `docs/paper.md` §2 reports that a closed-set CNN trained on ORACLE falls to chance at a new distance (Zahraa's
  reproduction).
* The ORACLE track shows what changes that: removing the channel before extracting the fingerprint.
* On WiSig, the same idea in its simplest form (removing the channel with the known preamble) removed device
  information as well (`docs/negative_results.md`, H07). This is a difference between the datasets and setups that
  neither study explains on its own.
* Both studies find that copying the claimed device's average traits passes about a fifth to a quarter of the time.
  So both recommend the fingerprint as a second factor only.
* The ORACLE track also tested the RIS as a defence (E33). Real radios were passed through measured RIS channels, and
  the access point used secret RIS states as a challenge. Accepted clones fell from 89 % to 22 % (pre-distorting
  clones from 83 % to 14 %), while genuine acceptance stayed at about 91 %. That is 64 decisions per cell, and the
  effect appeared only at 256 frames per decision; all runs are in `oracle/results/new_experiments/E33_all_runs.md`.
  Details and limits: `docs/paper.md` §8.

**Reproducing the ORACLE results.** See [`oracle/README.md`](oracle/README.md). Its `verify` stage recomputes every
table and compares it with the report: 107 of 107 match. That check replays the authors' saved per-frame traits, so it
confirms the analysis code, not a rerun from the raw recordings. The fast replay needs the trait cache
`oracle_cache.zip` (260.8 MB), published as the release
[`oracle-bundle-v1`](https://github.com/hawraasalloum1212-spec/rf-fingerprint/releases/tag/oracle-bundle-v1). With
it, all 79 stages rerun in about 75 minutes on Colab (measured, `oracle/results/logs/run_summary_full_run.csv`). The
full run from the raw ORACLE recordings also repeats the trait extraction (`oracle/data/README.md`).

## Repository layout

```
configs/default.yaml        every setting (paths, protocol, training, back-end, selection rule, attack, RIS, lockbox)
configs/smoke.yaml          tiny settings for the synthetic smoke test
src/rffa/                   the package
  data.py                   ManyTx -> flat memory-mapped cache, Dataset with (tx, rx, day) cells
  features.py               94 hardware measurements (waveform, PSD, short-training-field), non-ML quantities
  protocol.py               device folds, receivers, days, matched templates, trials, leakage assertions
  models.py, losses.py      CrnnHW, SpecCNN, OracleCNN; ArcFace, masked SupCon, cross-day SupCon
  train.py                  training of the three families, Encoder (packets -> embeddings)
  backend.py                receiver centering, cosine, PLDA, families, fusion systems
  quality.py                packet quality check (global / per receiver)
  evaluate.py, metrics.py   calibrated thresholds, EER/TAR/FAR, look-alikes, coverage, bootstrap, paired folds
  baselines.py              non-ML and LDA comparators
  attacks.py, ris.py        spectrum-copy attack; BRISC RIS emulation
  lockbox.py                manifest from counts only, freeze/verify, guarded download, access log
scripts/                    one script per step (see "Reproduce")
analysis/                   post-hoc analyses of the locked test, from committed result files only (outside the
                            freeze, so adding them does not reopen the locked test)
notebooks/                  thin Colab runners for the scripts
tests/                      pytest: metrics, leakage guards, signal operations, PLDA, the lockbox guard
results/                    committed outputs: tables.md, summary.json, selection.json, figures/, lockbox/
lockbox/                    manifest.json, FROZEN.json, ACCESS_LOG.md (the locked test's paper trail)
docs/                       research problem, rubric map, data and model cards, negative results, contributions
archive/                    the original notebooks of both tracks (provenance of every design choice)
oracle/                     the third track: distance-robust authentication on ORACLE (Aya Oueidat), with its own
                            pipeline, experiments, results and report (see "Third track" above)
```

## Data: where to download it

All data are public. Nothing has to be requested from the authors.

| dataset | used for | where to get it | size | license and citation |
|---|---|---|---|---|
| **WiSig ManyTx** | development: training, 5 device folds, selection, attack, RIS, edge | [WiSig page](https://cores.ee.ucla.edu/downloads/datasets/wisig) → *ManyTx* ([Google Drive file](https://drive.google.com/file/d/17EnvGFoflJEh1xhFC8wx5fhCuPYhWt2l/view?usp=sharing)). Save it as `ManyTx.pkl.zip`. | 2.5 GB | CC BY-NC-SA 4.0. S. Hanna, S. Karunaratne, D. Cabric, "WiSig: A Large-Scale WiFi Signal Dataset for Receiver and Channel Agnostic RF Fingerprinting", IEEE Access 10, 2022, doi:10.1109/ACCESS.2022.3154790 |
| **Full WiSig release** (16 receivers outside ManyTx, 23 transmitters, 4 days) | the locked test only | Nothing to download by hand. Notebook 03 fetches the 64 files listed in `lockbox/manifest.json`, after the freeze check, using the per-file Google Drive links that WiSig publishes in `IdSig_info.pkl` of [wisig-subset-creation](https://github.com/WiSig-dataset/wisig-subset-creation). The whole release is also in the [Full WiSig folder](https://drive.google.com/drive/folders/1r8cd4zZ7fwvN_iiyI_uDKbIFGZve49lw?usp=sharing) (42 GB zipped). If Google answers *"Too many users have viewed or downloaded this file recently"*, use the `USE_DRIVE_API` cell of notebook 03. | 16.6 GB of it | as WiSig |
| **BRISC** (measured RIS channels at 5 GHz) | the RIS constraint (`run_ris.py` only) | [Zenodo 10.5281/zenodo.18714621](https://zenodo.org/records/18714621): `antennaLog_pos1.mat` (2.2 GB) and `configurations_10000.mat` (10.9 MB). The pipeline reads one file derived from them, `brisc_pos1_config_means.npz` (17.8 MB). **It is in this repository:** [`third_party/brisc/`](third_party/brisc/README.md), with its license note and checksum. Notebook 02 uses it automatically. To rebuild it from Zenodo instead, run the setup cells and Part B (cells 30 to 45) of [`archive/Zahraa/01_EDA_ORACLE_BRISC.ipynb`](archive/Zahraa/01_EDA_ORACLE_BRISC.ipynb). They download the two files and need nothing from Part A (ORACLE). | none (17.8 MB in the repo); 2.2 GB to rebuild | CC BY 4.0. M. Piana, G. A. Alghisi, A. V. Guglielmi, G. Perin, F. Gringoli, S. Tomasin, "BRISC: A Dataset of Channel Measurements With a Reconfigurable Intelligent Surface at 5 GHz", Zenodo, 2026 |
| **ORACLE** `KRI-16Devices-RawData` (16 USRP X310 radios, 2 to 62 ft) | the third track (`oracle/`) and Zahraa's early notebooks. **Not used by the WiSig pipeline:** its "ORACLE-style CNN" comparator is only the network architecture, trained on WiSig. | [ORACLE page](https://www.genesys-lab.org/oracle) → Dataset #1, *Raw IQ samples of over-the-air transmissions from 16 X310 USRP radios* ([Northeastern University library](http://hdl.handle.net/2047/D20324547)). The library site blocks automated downloads, so download it in a browser. We received `neu_m044q5210.zip`, which holds `KRI-16Devices-RawData/` with one folder per distance. The ORACLE page notes that the samples are stored as 64-bit floats, not 32-bit as the metadata says, so read them as `np.complex128`. For the fast replay of `oracle/`, the trait cache [`oracle_cache.zip`](https://github.com/hawraasalloum1212-spec/rf-fingerprint/releases/tag/oracle-bundle-v1) (260.8 MB) replaces it ([`oracle/data/README.md`](oracle/data/README.md)). | 28 GB zip (10.24 GB per distance unzipped) | no license stated; cite K. Sankhe et al., "ORACLE: Optimized Radio clAssification through Convolutional neuraL nEtworks", IEEE INFOCOM 2019 |

**Folder layout the notebooks expect** (any folder of your own Google Drive; point `DATA_DIR` at it, step 3 below):

```
<DATA_DIR>/
    ManyTx.pkl.zip                              WiSig ManyTx (the only file you have to download)
    eda_outputs/brisc_pos1_config_means.npz     optional: your own rebuild of the BRISC file; without it notebook 02
                                                uses third_party/brisc/brisc_pos1_config_means.npz from the repository
```

Run outside notebook 02, `run_ris.py` takes the committed copy with
`--set paths.brisc_means=third_party/brisc/brisc_pos1_config_means.npz`. The setting is given on the command line, not
in `configs/`, so the frozen code stays unchanged (`verify_freeze` still passes). The override changes the printed
configuration hash, because the hash includes file paths. No experimental setting changes.

## Reproducing the results (for reviewers)

You need a Google account with Colab (a free T4 GPU is enough) and the data above in your own Google Drive.

**1. Put the data in your Drive (once).** Create a folder in *My Drive* (for example `rf_project`) and put
`ManyTx.pkl.zip` in it ([Data](#data-where-to-download-it)). The BRISC file for the RIS step comes with the repository.
Colab only sees your own *My Drive*, not files shared with you.

**2. Open the notebooks from GitHub** (Runtime → Change runtime type → **T4 GPU**, then Runtime → Run all):

| notebook | open in Colab |
|---|---|
| 00 setup and smoke test | [link](https://colab.research.google.com/github/hawraasalloum1212-spec/rf-fingerprint/blob/main/notebooks/00_setup_and_smoke_test.ipynb) |
| 01 data and cross-validation | [link](https://colab.research.google.com/github/hawraasalloum1212-spec/rf-fingerprint/blob/main/notebooks/01_data_and_cross_validation.ipynb) |
| 02 attack, RIS, edge, ablations, report | [link](https://colab.research.google.com/github/hawraasalloum1212-spec/rf-fingerprint/blob/main/notebooks/02_security_constraint_responsible_ml.ipynb) |
| 03 locked test | [link](https://colab.research.google.com/github/hawraasalloum1212-spec/rf-fingerprint/blob/main/notebooks/03_locked_test.ipynb) |
| **04 reproduction check (for reviewers, 1–2 h)** | [link](https://colab.research.google.com/github/hawraasalloum1212-spec/rf-fingerprint/blob/main/notebooks/04_reproduction_check.ipynb) |

**3. Choose where outputs go.** The first code cell of every notebook has two lines:

```python
DATA_DIR = "/content/drive/MyDrive/rf_project"   # the folder from step 1 that holds ManyTx.pkl.zip
OUT_DIR  = "/content/drive/MyDrive/rf_project"   # where the cache, models and results are written
```

If your folder from step 1 is `MyDrive/rf_project`, leave both lines as they are; otherwise set `DATA_DIR` to it. Keeping
outputs apart is cleaner: set `OUT_DIR = "/content/drive/MyDrive/rf_review"` (any folder in your own Drive, about 5 GB
free). If the data are in a Shared Drive, use `DATA_DIR = "/content/drive/Shareddrives/<drive name>/<folder>"`.

**4a. Reproduction check (about 1 to 2 hours): notebook 04.** Open notebook 04 and click Runtime → Run all; nothing
needs editing (only `DATA_DIR`, if your `ManyTx.pkl.zip` is elsewhere). A new output
folder in your Drive is created for every check, so every network is retrained from scratch. It works as follows:
* It makes a fresh clone of the version under review and runs the unit tests and the freeze check.
* It builds the data cache, then retrains and scores fold 0 from scratch (`FOLDS = [0, 1]` for two folds) and reruns
  the copy attack on those folds.
* It runs `analysis/check_reproduction.py`. That script compares every system's main EER with the committed
  `results/summary.json`. The committed file is read from git, so a locally overwritten copy cannot make it pass.
* The same script re-checks H1 and re-applies the pre-registered selection rule to the rerun folds.
* It writes `results/reproduction/<date>_<GPU>/` (report, rerun summary, environment: commit, GPU, `pip freeze`) and
  downloads it as `reproduction.zip`.

**4b. All five folds (about 3 hours, resumable).** Same notebook with `FOLDS = [0, 1, 2, 3, 4]`. This also checks the
5-fold means. For the complete development evidence (RIS, edge, explainability, training ablations, about 7 hours),
run notebooks 01 and 02. A disconnect costs nothing: run the notebook again, and finished networks and folds are
skipped.

**Tolerance.** 0.5 points of main EER per fold and 0.3 points on the 5-fold mean, fixed before the locked test. Why it
is set there, and which conclusions it can and cannot move: [`results/reproduction/tolerance.md`](results/reproduction/tolerance.md).
In short, H1 rests on gaps of 5.4 points or more and cannot be reversed inside the tolerance. The choice of `crnn_plda`
over the simpler `crnn_cos` (0.87 points against a 0.3-point margin) could in principle flip, so the check re-applies the
selection rule rather than assuming it.

**Recorded reproduction.** On 2026-12-02 an independent rerun with notebook 04 (fold 0, Colab T4, a fresh clone of commit `9164d87`, a new output folder) retrained all five networks from scratch (its training record and log are in the record). Nine of the ten systems reproduced the committed main EER bit for bit, because training is deterministic on the same GPU type and software, and `oracle_cos` came within 0.08 points. H1 holds and the pre-registered rule selects `crnn_plda` again. Verdict: main comparison reproduced, every system within tolerance ([`results/reproduction/2026-12-02_Colab_Tesla_T4/report.md`](results/reproduction/2026-12-02_Colab_Tesla_T4/report.md)). The recorded rerun covers fold 0 of the 5 development folds. Because training is deterministic on this GPU type and software (fold 0 reproduced bit for bit), the other folds run through the same code path. They have not been rerun, so the 5-fold means are not independently reproduced yet. Notebook 04 with `FOLDS = [0, 1, 2, 3, 4]` (about 3 hours) would do it.

`scripts/compare_reproduction.py` is the original, frozen checker. It does not check the selection
(`docs/known_issues.md`).

**5. The locked test.** It is evaluated once by the authors; its paper trail is committed: `lockbox/manifest.json`
(chosen from packet counts only), `lockbox/FROZEN.json` (hashes of the code at the freeze), `lockbox/ACCESS_LOG.md`
(every freeze, download and evaluation) and `results/lockbox/`. To check that the code you are looking at is the frozen
code, run the line below. The tag `lockbox-freeze` points to commit `2cfb88c`, the first commit that contains
`lockbox/FROZEN.json`. Its hashed files equal those recorded in that file, which names `269e921`, the commit just before
the freeze commit. The check also passes on the current `main`, because nothing hashed has changed since; later work is
outside `src/`, `configs/` and `scripts/` (for example `analysis/`).

```python
!python -c "import sys; sys.path.insert(0, 'src'); from rffa.lockbox import verify_freeze; print(verify_freeze()['frozen_at'])"
```

An independent rerun of the locked test is possible (notebook 03 from the download cell on) but is refused unless a reason
is given (`--rerun-reason "reviewer reproduction"`), and the reason is logged.

**6. Tracing a number to its inputs.** Every row of `results/tables.md` comes from `results/summary.json`, which aggregates
`<OUT_DIR>/rffa_runs/results/cv/fold<k>.json`. Each fold file stores the configuration hash (`config_hash`, from
`configs/default.yaml` plus overrides), the networks' training settings and curves, and the trial counts; the per-trial
scores are in `scores_fold<k>.npz`, the trained networks in `rffa_runs/models/fold<k>/`, the fold's devices and receivers in
`rffa_runs/folds/fold<k>.json`, and the data audit in `results/data_audit.json`.

## Reproduce (all steps, for the authors)

Everything runs on Google Colab with a T4 GPU and the project folder on Google Drive (`MyDrive/rf_project`, which holds
`ManyTx.pkl.zip` and the BRISC file; the BRISC file also comes with the repository in `third_party/brisc/`, see
[Data](#data-where-to-download-it)). Paths are in `configs/default.yaml`. Each step resumes after a disconnect.

| step | command | time (T4) | writes |
|---|---|---|---|
| 0 | `python -m pytest` and `python scripts/smoke_test.py --fresh` | 3 min (2.5 min measured on an RTX 5060 laptop GPU) | `runs/smoke/` |
| 1 | `python scripts/prepare_data.py` | 15 min | cache + `results/data_audit.json` |
| 2 | `python scripts/run_cv.py` | 2.5 h | per-fold networks, embeddings, results |
| 3 | `python scripts/run_attack.py` | 30 min | attack results |
| 4 | `python scripts/run_ris.py`, `run_edge.py --folds 0`, `run_explain.py --folds 0` | 1 h | constraint, edge, occlusion |
| 5 | `python scripts/run_train_ablation.py --folds 0 1 2` | 1.5 h | training-recipe ablations |
| 6 | `python scripts/report.py` | 1 min | `results/` tables, figures, **selection** |
| 7 | `python scripts/lockbox_index.py` → fill `PREREGISTRATION.md` §6 → `python scripts/freeze.py` → commit + tag | — | `lockbox/` |
| 8 | `python scripts/lockbox_download.py` then `python scripts/run_lockbox.py` (once) | 1.5 h | `results/lockbox/` |

The notebooks `notebooks/00` to `03` run exactly these commands. Locally (with an NVIDIA GPU):
`pip install -e .[dev]`, then the same commands with `--config` pointing at a YAML that sets the paths.

**Tolerance of a rerun.** cuDNN LSTMs are not bit-exact across GPUs; Hawraa nb 29 saw a near-tied PLDA setting flip on
another Colab machine (0.008 EER on one fold). A rerun is a reproduction if the main EER of every candidate is within
0.5 points per fold and 0.3 points on the 5-fold mean, and the selection is unchanged.

## How the locked test stays untouched

1. Its receivers and devices are chosen from **packet counts** only (`lockbox_index.py`).
2. `freeze.py` hashes `src/`, `configs/`, `scripts/` and the preregistration into `lockbox/FROZEN.json`.
3. `lockbox.download()` and `run_lockbox.py` call `verify_freeze()`: any changed file refuses the download and the run.
4. Every freeze, download and evaluation is appended to `lockbox/ACCESS_LOG.md`; a second evaluation needs a stated reason.

The log mixes UTC (Colab) and local time (laptop) and has two EVALUATE rows, of which only one scored anything. A
plain-language timeline showing that the test was scored once is in [`docs/paper.md`](docs/paper.md), section 9.

## Authors

Aya Oueidat, Hawraa Salloum, Zahraa Salloum — EECE 490/690. Who did what: [`docs/contributions.md`](docs/contributions.md).
Data: WiSig (Hanna, Karunaratne, Cabric, IEEE Access 2022) and BRISC. License: MIT.
