# Distance-Robust RF-Fingerprint Authentication on ORACLE

**Aya Oueidat, Hawraa Salloum, Zahraa Salloum** · American University of Beirut · EECE 490 (Machine Learning)

A radio device says *"I am transmitter X"*. Can the receiver check this claim from the hardware imperfections in the signal alone, when the transmitter is at a distance the system never saw, when the device is new, or when an attacker copies the target's traits?

This folder (`oracle/`, the third track of the repository; the WiSig study is at the repository root) holds the complete pipeline: an IEEE 802.11a receiver that removes the channel, 11 transmitter traits, the authentication system, and every experiment in the report ([docs/report.pdf](docs/report.pdf)).

## Main results

All thresholds are fixed on the 38 ft validation recordings and applied unchanged to the test data.

| Question | Result | Stage |
|---|---|---|
| Do the traits belong to the radio and not to the distance? | Share of trait variance explained by the radio (ICC): CFO 0.997, IQ imbalance 0.905, LO leakage 0.903; channel shape only 0.064 | `icc` |
| Final test on samples never processed before (run once, methods frozen) | 87.1 % genuine acceptance, 0.25 % acceptance of strangers | `Z2` |
| New radio enrolled from one recording, without retraining | 84.0 % genuine acceptance, vs 85.3 % for radios seen in training | `E11` |
| Are the learned drift directions what matters? (control) | Random directions instead of the learned ones: 27.7 % vs 3.4 % | `E18` |
| Attacker copies the target's traits | Copying the CFO: 0.56 % accepted. Copying CFO + IQ + LO: 24.3 % accepted | `E13` |

Negative results are reported too. The published ORACLE accuracy does not hold beyond the same recording session (P-series, `tables`), and the per-subcarrier IQ profile is mostly receiver and channel (E24a).

## Repository layout

```
├── src/oracle_auth/        pipeline runner and command line
├── scripts/                export_bundle_colab.py (builds the replay bundle from the saved Drive files)
├── experiments/            one file per experiment, in run order (stages.json)
│   ├── 00_setup/           configuration, 802.11a receiver, channel-free traits, evaluation harness
│   ├── 01_operating_points/ … 09_iq_profile/
│   └── stages.json         run order, titles, output tables
├── data/                   bundle for the fast replay (manifest, frame check; cache from the release)
├── results/                outputs of the full Colab run (see results/README.md)
│   ├── paper/              every result table of the report + X2_reproduction_check.csv (107/107 MATCH)
│   ├── new_experiments/    E25-E34 tables
│   ├── figures/            every figure
│   └── logs/               the printed output of every stage + run summaries
├── docs/                  report.pdf, notebook_notes.md (the notebook's explanations)
└── tests/                  tests of the runner
```

## Quick start: rerun everything without the 10 GB of raw data

```bash
git clone https://github.com/hawraasalloum1212-spec/rf-fingerprint.git && cd rf-fingerprint/oracle
pip install -e ".[neural,test]"
wget https://github.com/hawraasalloum1212-spec/rf-fingerprint/releases/download/oracle-bundle-v1/oracle_cache.zip
unzip oracle_cache.zip -d data/bundle      # -> data/bundle/cache/*.npz
python -m oracle_auth run            # all 79 stages, in order (replay mode is detected automatically)
```

In Google Colab, use the same lines with `!` in front and `%cd rf-fingerprint/oracle` for the `cd`, or open [notebooks/run_on_colab.ipynb](notebooks/run_on_colab.ipynb).

The last stage, `verify`, compares every table of this run with `results/paper/`. It prints MATCH or DIFFERS per table and writes `results/run/X2_reproduction_check.csv`.

- **Run time (Colab, measured):** 75.6 min for the 79 stages, plus 18.5 min for E25-E32 (`results/logs/run_summary_*.csv`).
- **Result of the check:** all 107 tables MATCH, largest difference 0 (`results/paper/X2_reproduction_check.csv`). The replay starts from the saved per-frame traits, so this confirms that the analysis code reproduces every table; a rerun from the raw recordings (below) also repeats the trait extraction.

Each stage writes its printed output to `results/logs/`, its figures to `results/figures/` and its tables to `results/run/`.

### Useful commands

```bash
python -m oracle_auth list                    # every stage with its title
python -m oracle_auth run --until Z2          # stop after the final untouched test
python -m oracle_auth run --only E31,E32          # only these (after the setup stages and what they require): minutes
python -m oracle_auth run --keep-going        # do not stop at a failed stage
python -m oracle_auth run --with export       # also write the reproduction bundle (needs the raw-data setup)
pytest -q                                     # tests of the runner
```

## Full run from the raw recordings

1. Get `KRI-16Devices-RawData` (see [data/README.md](data/README.md)).
2. Run `ORACLE_RAW=/path/to/KRI-16Devices-RawData ORACLE_WORK=results/run python -m oracle_auth run`. In Colab, put the data on Google Drive instead and no variables are needed.
3. The traits of all 352 recordings are extracted first. This takes several hours and can be resumed. Z1 additionally processes samples 8 M to 20 M.

| Variable | Meaning | Default |
|---|---|---|
| `ORACLE_RAW` | raw dataset folder | searched on Google Drive |
| `ORACLE_BUNDLE` | replay bundle | `data/bundle` |
| `ORACLE_WORK` | where tables and caches are written | `results/run` (replay), Drive folder (full) |
| `ORACLE_EXPECTED` | reference tables for `verify` | `results/paper` |

## Evaluation protocol (no leakage)

- **Distances:**
  - enrollment at 2, 14, 26, 50 and 62 ft;
  - validation at 38 ft (every threshold and every choice);
  - test at 8, 20, 32, 44 and 56 ft.
  - A second, never-inspected split confirms the main findings (E9c).
- **Final test (Z2):** samples 8 M to 20 M of each test recording. These samples were never processed until all methods were frozen, and Z2 was run once.
- **Open set:**
  - new radios are left out of all training (E1, E11);
  - strangers are never trained and never registered (E12).
- **Randomness:** seeds are fixed, so the same input gives the same tables. The neural baseline P5 can vary slightly between machines.

## How the pipeline runs

The stages share one namespace and run in a fixed order. Later experiments reuse what earlier ones built: the receiver, the traits, the fitted models and the thresholds. `src/oracle_auth/runner.py` runs them one after another, as the study was carried out. It saves the logs and figures and stops at the first failure. Each stage file starts with a header that says what it tests.

## Experiments

**Setup: receiver, traits, evaluation** (`experiments/00_setup/`)

| # | Stage | What it tests | Output tables |
|---|---|---|---|
| 1 | [config](experiments/00_setup/001_config_configuration_and_data.py) | Configuration: paths, distance split, constants, list of recordings (raw or replay) | – |
| 2 | [receiver](experiments/00_setup/002_receiver_ieee80211a_receiver.py) | IEEE 802.11a preamble, Schmidl-Cox frame detector and the frame check on real recordings | – |
| 3 | [features](experiments/00_setup/003_features_channel_free_traits.py) | Channel removal (LTF estimate, equalization, pilot tracking) and the per-frame transmitter traits | – |
| 4 | [icc](experiments/00_setup/004_icc_trait_stability_icc.py) | Did the filter remove the distance? Stability (ICC) of every trait across recordings | `icc_v1.csv`, `icc_v2.csv` |
| 5 | [eval](experiments/00_setup/005_eval_evaluation_harness.py) | Evaluation harness: representations, classifiers, the three scenarios (S1-S3) | `results_all.csv` |
| 6 | [tables](experiments/00_setup/006_tables_paper_tables.py) | Paper tables: one configuration per scenario, chosen on 38 ft only | `paper_table.csv` |

**Operating points and attacker pairs** (`experiments/01_operating_points/`)

| # | Stage | What it tests | Output tables |
|---|---|---|---|
| 7 | [A1](experiments/01_operating_points/007_A1_operating_points.py) | OPERATING POINTS: FRR, FAR targets (1 %, 0.1 %, 0.01 %), worst attacker pair | `operating_points.csv`, `test_eer_descriptive.csv` |
| 8 | [A2](experiments/01_operating_points/008_A2_all_attacker_target_pairs.py) | ALL ATTACKER-TARGET PAIRS AT EVERY DISTANCE | `auth_most_dangerous_attacker.csv`, `auth_pairs_per_distance.csv`, `auth_pairs_stability.csv` … |
| 9 | [A3](experiments/01_operating_points/009_A3_registered_stranger_impostor.py) | REGISTERED / STRANGER / IMPOSTOR | `auth_registered_stranger_impostor.csv` |
| 10 | [A3c](experiments/01_operating_points/010_A3c_registered_stranger_impostor_consistent.py) | REGISTERED / STRANGER / IMPOSTOR — CONSISTENT WITH A1/A2 | `auth_A3c_calibration.csv`, `auth_A3c_records.csv`, `auth_A3c_side_by_side.csv` … |
| 11 | [A4](experiments/01_operating_points/011_A4_identity_consistent_margin_stepup.py) | IDENTITY-CONSISTENT VERIFICATION + MARGIN + STEP-UP | `auth_A4_dangerous_pairs.csv`, `auth_A4_rules.csv` |
| 12 | [A5](experiments/01_operating_points/012_A5_joint_calibration.py) | JOINT CALIBRATION + FAILURE BREAKDOWN (needs the A3c cell above) | `auth_A5_access.csv`, `auth_A5_calibration.csv`, `auth_A5_failures.csv` … |
| 13 | [A6](experiments/01_operating_points/013_A6_target_specific_thresholds.py) | TARGET-SPECIFIC THRESHOLDS + COMPETITOR MARGIN (A1/A2 model unchanged) | `auth_A6_pairs.csv`, `auth_A6_results.csv`, `auth_A6_val_targets.csv` |
| 14 | [A7](experiments/01_operating_points/014_A7_same_gar_comparison.py) | SAME-GAR COMPARISON: T3 vs a STRICTER GLOBAL THRESHOLD (run after A6) | `auth_A7_paired.csv`, `auth_A7_same_gar.csv` |

**Published methods and baselines** (`experiments/02_published_baselines/`)

| # | Stage | What it tests | Output tables |
|---|---|---|---|
| 15 | [P0](experiments/02_published_baselines/015_P0_shared_experiment_harness.py) | SHARED HARNESS FOR THE PAPER EXPERIMENTS (run once, right after section 5) | – |
| 16 | [C2](experiments/02_published_baselines/016_C2_snr_conditioned_references.py) | SNR-CONDITIONED REFERENCES WITH SEVERAL ENROLLMENT DISTANCES (your idea + the paper's enrollment) | `C2_feasibility.csv`, `C2_paired.csv`, `C2_results.csv` |
| 17 | [C2b](experiments/02_published_baselines/017_C2b_snr_conditioned_check.py) | C2 check: (1) did the conditioning finish?  (2) is best match better than simply a stricter global threshold? | – |
| 18 | [C1](experiments/02_published_baselines/018_C1_channel_conditioned_enrollment.py) | CHANNEL-CONDITIONED ENROLLMENT: "make device A at 8 ft look like it is at the probe's distance" | `C1_feasibility.csv`, `C1_paired.csv`, `C1_results.csv` |
| 19 | [P1](experiments/02_published_baselines/019_P1_distance_invariance_diagnosis.py) | PAPER 1 (distance-invariant RFF) — DIAGNOSIS: which traits change with distance? | `P1_feature_stability.csv`, `P1_pair_separation.csv`, `P1_shift_by_distance.csv` |
| 20 | [P2](experiments/02_published_baselines/020_P2_fisher_feature_selection.py) | DISTANCE-ROBUST FEATURE SELECTION (Methodology 1) | – |
| 21 | [P2b](experiments/02_published_baselines/021_P2b_fisher_selection_check.py) | P2b CHECK: is Fisher feature selection better than the baseline at EVERY genuine-acceptance level? (run after … | – |
| 22 | [P3](experiments/02_published_baselines/022_P3_pair_aware_metric_learning.py) | PAIR-AWARE WEIGHTING / REGULARIZED METRIC LEARNING (Methodology 2) | – |
| 23 | [P4](experiments/02_published_baselines/023_P4_open_set_evt.py) | PAPER 3 (open-set prototypes + extreme value theory) — known-device check | `P4_openset.csv` |
| 24 | [P5](experiments/02_published_baselines/024_P5_triplet_domain_adversarial.py) | PAPER 2 (triplet + domain-adversarial) and the UNSUPERVISED CONTRASTIVE paper | – |
| 25 | [P6](experiments/02_published_baselines/025_P6_coral_alignment.py) | PAPER 1 (domain adaptation) — CORAL alignment of each unlabeled probe session | – |
| 26 | [fix1](experiments/02_published_baselines/026_fix1_restore_receiver_decision.py) | Restore the receiver's symbol-decision function (A5 redefined a function of the same name) | – |
| 27 | [P7](experiments/02_published_baselines/027_P7_snr_vs_distance.py) | IS IT JUST SNR? real 62 ft vs 56 ft recordings degraded to the SAME SNR | `P7_snr_vs_distance.csv`, `P7_trait_shift.csv` |
| 28 | [P8](experiments/02_published_baselines/028_P8_repeated_attacks.py) | REPEATED ATTACKS and a "two consecutive acceptances" policy | `P8_consecutive.csv`, `P8_repeated_attacks.csv` |
| 29 | [P9](experiments/02_published_baselines/029_P9_worst_pair_uncertainty.py) | HOW CERTAIN IS THE WORST-PAIR FAR? | – |
| 30 | [P10](experiments/02_published_baselines/030_P10_summary_same_gar.py) | SUMMARY — every method vs the baseline, at the SAME validation GAR | `P10_per_distance.csv`, `P10_summary.csv`, `P_all_results.csv` |

**Deployment policies** (`experiments/03_deployment/`)

| # | Stage | What it tests | Output tables |
|---|---|---|---|
| 31 | [D1](experiments/03_deployment/031_D1_cascade_authentication.py) | CASCADE AUTHENTICATION ("speculative" early decisions): decide fast when sure, wait when unsure | `D1_cascade.csv` |
| 32 | [D2](experiments/03_deployment/032_D2_step_up_authentication.py) | STEP-UP AUTHENTICATION (accept / ask for a password / reject) + the SECURITY-USABILITY FRONTIER | `D2_stepup.csv` |
| 33 | [D3](experiments/03_deployment/033_D3_confusability_graph_figures.py) | FIGURES: CONFUSABILITY GRAPH of the 16 radios + the DISTANCE DIRECTION in trait space | – |
| 34 | [D3b](experiments/03_deployment/034_D3b_distance_direction_clean.py) | DISTANCE DIRECTION without the failed capture (3123D58, 2 ft, run 1; SNR 0.9 dB) | – |
| 78 | [D4](experiments/03_deployment/078_D4_outlier_sensitivity.py) | Sensitivity check: S3 with vs without the outlier enrollment recording (3123D58, 2 ft, run 1) | – |
| 79 | [D3c](experiments/03_deployment/079_D3c_largest_drift_recordings.py) *(optional)* | Inspection: the 8 recordings that drift most along the distance direction (printout) | – |

**Open set and new radios** (`experiments/04_open_set_and_new_radios/`)

| # | Stage | What it tests | Output tables |
|---|---|---|---|
| 35 | [E1](experiments/04_open_set_and_new_radios/035_E1_new_radio_enrollment.py) | APPROVED NEW-RADIO ENROLLMENT WITHOUT REFITTING (leave-one-radio-out, S3 protocol) | `E1_new_radio_enrollment.csv` |
| 36 | [E1b](experiments/04_open_set_and_new_radios/036_E1b_lifecycle_distance_gate.py) | SAME LIFECYCLE + A DISTANCE GATE (Mahalanobis, same frozen LDA) TO FLAG UNKNOWN RADIOS | `E1b_lifecycle_gate.csv` |
| 37 | [E1c](experiments/04_open_set_and_new_radios/037_E1c_unregistered_attacker.py) | UNREGISTERED RADIO AS AN ATTACKER — per-claim FAR (comparable to the paper's FAR), 0.1 % target | `E1c_unregistered_attacker.csv` |
| 38 | [E2](experiments/04_open_set_and_new_radios/038_E2_unknown_device_tradeoff.py) | CAN WE BLOCK UNKNOWN DEVICES BETTER? decision length x distance-gate level (leave-one-radio-out) | `E2_unknown_device_tradeoff.csv` |
| 39 | [E3](experiments/04_open_set_and_new_radios/039_E3_distance_aware_gate.py) | DISTANCE-AWARE GATE: gate radius calibrated on held-out ENROLLED distances (no test data) | `E3_distance_aware_gate.csv` |
| 40 | [E4](experiments/04_open_set_and_new_radios/040_E4_two_branch_system.py) | TWO-BRANCH SYSTEM: router "is this a registered radio?" -> insider branch or unknown branch | `E4_two_branch.csv` |
| 41 | [E5](experiments/04_open_set_and_new_radios/041_E5_gate_matched_gar.py) | (a) GATE vs NO GATE AT THE SAME GAR  (b) ARE D58 AND D79 SEPARABLE AT ALL? | `E5a_gate_matched_gar.csv`, `E5b_D58_vs_D79_separability.csv` |
| 42 | [E6](experiments/04_open_set_and_new_radios/042_E6_richer_features.py) | RICHER RF REPRESENTATION vs THE UNKNOWN-DEVICE ATTACK (leave-one-radio-out, same protocol as E2) | `E6_richer_features.csv` |
| 43 | [E7](experiments/04_open_set_and_new_radios/043_E7_direction_ablation.py) | "DIRECTION ABLATION" (from the refusal-direction idea): project out the distance-drift directions | `E7_direction_ablation.csv` |
| 44 | [E8](experiments/04_open_set_and_new_radios/044_E8_jitter_and_trajectory.py) | TWO NEW FINGERPRINTS TESTABLE ON ORACLE: (a) packet-to-packet JITTER, (b) each radio's own DRIFT TRAJECTORY | `E8_jitter_trajectory.csv` |
| 45 | [E9](experiments/04_open_set_and_new_radios/045_E9_gar_far_curves_paper_split.py) | Full GAR-vs-FAR curves on the paper's distance split | `E9_curves.csv` |
| 46 | [E9c](experiments/04_open_set_and_new_radios/046_E9c_gar_far_curves_confirmation_split.py) | Same curves on a fresh, never-inspected distance split (switch, run, restore) | `E9_curves.csv` |
| 47 | [E9s](experiments/04_open_set_and_new_radios/047_E9s_both_splits_summary.py) | both_splits_summary | `E9_curves.csv` |
| 48 | [E10](experiments/04_open_set_and_new_radios/048_E10_more_packets_lookalike.py) | MORE PACKETS + LOOK-ALIKE FAR: 256 / 512 / 1024 / 2048 packets, BOTH distance splits | `E10_more_packets_lookalike.csv` |
| 61 | [E11](experiments/04_open_set_and_new_radios/061_E11_leave4out_new_radios.py) | LEAVE-4-RADIOS-OUT: NEW RADIOS NEVER SEEN IN TRAINING, ATTACKED BY OTHER UNSEEN RADIOS | `E11_leave4out_new_radios.csv` |
| 63 | [E12](experiments/04_open_set_and_new_radios/063_E12_full_open_set.py) | FULL OPEN SET: KNOWN radios + NEW radios (never trained) + STRANGERS (never trained, never registered) | `E12_full_open_set.csv` |
| 82 | [E10v1](experiments/04_open_set_and_new_radios/082_E10v1_more_packets_full_recordings.py) *(optional)* | Twins with more evidence: 512-2048 packets per decision (needs the FULL 20 M recordings, N_READ = 20_000_000) | `E10_more_packets.csv` |

**Advanced verifiers** (`experiments/05_advanced_verifiers/`)

| # | Stage | What it tests | Output tables |
|---|---|---|---|
| 49 | [F1](experiments/05_advanced_verifiers/049_F1_identity_specific_region.py) | IDENTITY-SPECIFIC ACCEPTANCE REGION ("is this signal shaped like D79's OWN variation?") | `F1_identity_gate.csv`, `F1_windows.csv` |
| 50 | [F2](experiments/05_advanced_verifiers/050_F2_risk_aware.py) | RISK-AWARE AUTHENTICATION: stricter treatment only for identities that have a close look-alike | `F2_risk_aware.csv` |
| 51 | [F3](experiments/05_advanced_verifiers/051_F3_sequential.py) | SEQUENTIAL (ADAPTIVE) AUTHENTICATION: decide at 256 packets when sure, listen to 512 only when unsure | `F3_sequential.csv` |
| 52 | [F4](experiments/05_advanced_verifiers/052_F4_likelihood_ratio.py) | CLAIMED-IDENTITY LIKELIHOOD RATIO:  Λ_A(x) = log p(x / A) − log p(x / background) | `F4_likelihood_ratio.csv` |
| 53 | [F5](experiments/05_advanced_verifiers/053_F5_sprt.py) | SEQUENTIAL PROBABILITY RATIO TEST (SPRT) WITH A PACKET-CORRELATION MODEL | `F5_sprt.csv` |
| 54 | [G1](experiments/05_advanced_verifiers/054_G1_graph_guided_hybrid.py) | GRAPH-GUIDED HYBRID VERIFICATION (stage 1 = current system, stage 2 = specialised verifier for the claimed rad… | `G1_hybrid_graph.csv` |
| 55 | [G1b](experiments/05_advanced_verifiers/055_G1b_graph_ablation.py) | DOES THE GRAPH MATTER? Confusability-graph neighbourhood verification vs RANDOM neighbours | `G1b_graph_ablation.csv` |
| 56 | [H1](experiments/05_advanced_verifiers/056_H1_combined_pipeline.py) | THE COMBINED PIPELINE (+ "multi-agent" vote) WITH A FULL ABLATION | `H1_pipeline.csv` |
| 57 | [H2](experiments/05_advanced_verifiers/057_H2_session_level.py) | SESSION LEVEL: "security proxy" (attempt budget / lockout) + "durable agent" (continuous re-authentication) | `H2_sessions.csv` |
| 76 | [G2](experiments/05_advanced_verifiers/076_G2_trajectory_consistency.py) | TRAJECTORY-CONSISTENT AUTHENTICATION: is the evidence STABLE as packets arrive? | `G2_trajectory.csv` |

**Final untouched test and reproduction** (`experiments/06_final_untouched_test/`)

| # | Stage | What it tests | Output tables |
|---|---|---|---|
| 58 | [fix2](experiments/06_final_untouched_test/058_fix2_restore_receiver_decision.py) | Restore the receiver's symbol-decision function before processing new samples | – |
| 59 | [Z1](experiments/06_final_untouched_test/059_Z1_untouched_samples.py) | PROCESS THE NEVER-SEEN PART OF THE RECORDINGS (samples 8 M – 20 M) FOR AN UNTOUCHED FINAL TEST | – |
| 60 | [untouched](experiments/06_final_untouched_test/060_untouched_untouched_helper.py) | Helper: swap test recordings for their never-seen part (used by E11) | – |
| 62 | [Z2](experiments/06_final_untouched_test/062_Z2_final_frozen_comparison.py) | FINAL FROZEN COMPARISON ON UNTOUCHED DATA (run ONCE; whatever it shows is what the paper reports) | `Z2_final_untouched.csv`, `Z2_final_windows.csv` |
| 80 | [verify](experiments/06_final_untouched_test/080_verify_reproduction_check.py) | Reproduction check: every recomputed table against the one in the report | `X2_reproduction_check.csv` |
| 81 | [export](experiments/06_final_untouched_test/081_export_export_reproduction_bundle.py) *(optional)* | Export the reproduction bundle (per-frame traits, manifest, reference tables, versions) | `*.csv` |

**Spoofing and anti-spoofing** (`experiments/07_spoofing/`)

| # | Stage | What it tests | Output tables |
|---|---|---|---|
| 64 | [S0](experiments/07_spoofing/064_S0_cfo_clock_link.py) | ARE CFO AND CLOCK DRIFT LINKED? (same oscillator -> should move together across radios) | – |
| 65 | [E13](experiments/07_spoofing/065_E13_spoofing.py) | SPOOFING: STRANGERS WHO COPY THE TARGET'S HARDWARE TRAITS | `E13_spoofing.csv` |
| 66 | [E14](experiments/07_spoofing/066_E14_anti_spoofing.py) | ANTI-SPOOFING DEFENSES: checks a spoofer cannot pass by copying the target's AVERAGE traits | `E14_antispoofing.csv` |
| 67 | [E15](experiments/07_spoofing/067_E15_anti_spoofing_matched_gar.py) | ANTI-SPOOFING, ROUND 2: OSCILLATOR WANDER + TRAIT CO-MOVEMENT, compared AT THE SAME GAR | `E15_antispoofing_matched.csv` |
| 68 | [E16](experiments/07_spoofing/068_E16_lookalike_verifiers.py) | NEW VERIFIERS FOR HARDWARE LOOK-ALIKES: (A1) cohort likelihood ratio, (A2) channel-robust LR, (C) worst-pair (… | `E16_new_verifiers.csv` |
| 69 | [E17](experiments/07_spoofing/069_E17_confusability_aware_evidence.py) | (B) CONFUSABILITY-AWARE EVIDENCE: more packets only for claims of radios that have close look-alikes | `E17_risk_aware_packets.csv` |

**Population drift transfer (proposed method)** (`experiments/08_drift_transfer/`)

| # | Stage | What it tests | Output tables |
|---|---|---|---|
| 70 | [E18](experiments/08_drift_transfer/070_E18_drift_transfer_ablation.py) | ABLATION OF THE PROPOSED METHOD: "POPULATION DRIFT TRANSFER" FOR ONE-RECORDING ENROLLMENT | `E18_drift_transfer_ablation.csv` |
| 71 | [E19](experiments/08_drift_transfer/071_E19_hierarchical.py) | HIERARCHICAL POPULATION-TO-DEVICE AUTHENTICATION (combines the three parts that worked) | `E19_hierarchical.csv` |
| 72 | [E20](experiments/08_drift_transfer/072_E20_adaptive_shrinkage.py) | DATA-ADAPTIVE SHRINKAGE: each radio trusts its OWN spread in proportion to how much data it has | `E20_adaptive_shrinkage.csv` |
| 73 | [E21](experiments/08_drift_transfer/073_E21_k_sensitivity.py) | SENSITIVITY: HOW MANY DRIFT DIRECTIONS (k = 0 ... 5)? | `E21_k_sensitivity.csv` |
| 74 | [E22](experiments/08_drift_transfer/074_E22_eigenfingerprint_baseline.py) | BASELINE COMPARISON: RF EIGENFINGERPRINTS vs OUR DRIFT-SUBSPACE TRANSFER (same open-set protocol) | `E22_eigenfingerprint_baseline.csv` |
| 75 | [E23](experiments/08_drift_transfer/075_E23_nuisance_baselines_plda.py) | ESTABLISHED NUISANCE-COMPENSATION METHODS vs OURS, + a new combination (drift transfer + PLDA) | `E23_nuisance_baselines_plda.csv` |

**Per-subcarrier IQ profile** (`experiments/09_iq_profile/`)

| # | Stage | What it tests | Output tables |
|---|---|---|---|
| 77 | [E24a](experiments/09_iq_profile/077_E24a_iq_profile_pilot.py) | PILOT: PER-SUBCARRIER I/Q-IMBALANCE PROFILE — is there radio-specific information beyond the one-number IQ tra… | `E24a_iq_profile_pilot.csv` |

## Exploratory ideas tested after the main study (pass bars fixed before running): 2 of 8 passed

E25-E32 were run on development data only, after the main study and its final untouched test (Z2) were complete. **None of them changes the main results or the final test.** Each states its pass bar before running and prints PASS or FAIL. Two passed: E30, and E31 with a per-device key. The six that failed are also listed with the repository's other negative results in [`docs/negative_results.md`](../docs/negative_results.md). Tables in `results/new_experiments/`, printed output in `results/logs/`.

| # | Experiment | Verdict |
|---|---|---|
| E25 | competitor margin and step-up against strangers on the final open-set system (A4/A6 tested insiders only) | FAIL |
| E26 | anchor-relative fingerprint ("project everything against one device"), alone and with drift transfer | FAIL |
| E27 | distance estimation (device charting) from the drift subspace that authentication removes | FAIL |
| E28 | security-constrained fingerprint shrinking: accuracy rule vs worst-pair rule | FAIL |
| E29 | competitor elimination: each radio's smallest trait set that rules out every other radio | FAIL |
| E30 | certified progressive authentication: early rejection from the cheap traits with an exact bound | **PASS** |
| E31 | privacy: cross-network linkage of protected fingerprint databases (DPGO / per-device key) | DPGO FAIL, **per-device key PASS** |
| E32 | spoofing: stage at which each copy is caught, and per-group gates vs one full gate | FAIL |
| E33 | RIS challenge-response on real ORACLE radios through measured BRISC RIS channels (y = Hx + n): a perfect hardware clone fools the fingerprint (89 %); secret RIS states cut it to 22 % (pre-distorting clone 83 % -> 14 %) with genuine at 91 %; all runs reported in `results/new_experiments/E33_all_runs.md` (effect only at 256 frames) | result (no pass bar; pilot) |
| E34 | private AND fast: stage-wise per-device key (Cholesky whitening in measurement order, rotations within each stage) | **exactness PASS** (every early rejection and decision kept, error 1e-12; the E31 key breaks the bound, error 8128); **linkage FAIL** by the pre-set bar (13.1 % vs <= 12.5 %; E31 key 15.6 %, chance 6.2 %) |

Run them with `python -m oracle_auth run --only E25,E26,E27` (any list of ids).

## Data and citation

The ORACLE dataset is by K. Sankhe et al., "ORACLE: Optimized Radio clAssification through Convolutional neuraL nEtworks", IEEE INFOCOM 2019. Please cite it together with this work if you use the code.
