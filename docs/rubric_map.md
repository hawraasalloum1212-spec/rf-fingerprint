# Where each research-rubric criterion is answered

| # | criterion | where the evidence is |
|---|---|---|
| 1 | Research problem | `docs/research_problem.md` (prior work, the documented contradiction between the tracks, who needs the answer) |
| 2 | Question and test | `PREREGISTRATION.md` §1–2: hypotheses, and what a positive, negative or inconclusive outcome permits |
| 3 | Credible comparator | non-ML CFO + spectrum template (Zahraa nb 47), hand-crafted LDA (Hawraa nb 03), ORACLE-style CNN (Sankhe 2019): same trials, templates, quality check, thresholds (`baselines.py`, `run_cv.py`); the non-ML weight is tuned on training devices only, so tuning effort is matched |
| 4 | Research contribution | one-at-a-time scoring ablations of the selected system and training-recipe ablations (`run_cv.py`, `run_train_ablation.py`; tables in `results/tables.md`); fusion vs single family is H2 |
| 5 | Data and test validity | `protocol.py` assertions + `tests/test_protocol.py` (device, receiver, day and packet separation, queries never in templates); `results/data_audit.json` (NaN, duplicates across cells); epochs chosen on validation devices/receivers only; the locked test (§5 of the preregistration, `lockbox/`) protects the final evidence from model selection |
| 6 | Strength of result | 5 device folds, mean ± sd, paired fold differences and t test, 90 % device-bootstrap intervals (`metrics.py`) |
| 7 | Failure and rival explanations | look-alike devices (model-independent definition), per-receiver and per-device errors, the quality check's coverage cost, band occlusion (does the system read the receiver's band edges?) |
| 8 | Approved constraint | RIS emulation with measured BRISC responses at 20/10/0 dB (`run_ris.py`), 8-bit CPU deployment (`run_edge.py`) |
| 9 | Responsible ML | spoofing (copy attack ladder, the selection's security bar), fairness across receivers and devices (quality-check pass rates per receiver, per-device FRR), data use (no personal data; devices are lab radios; WiSig license), limits of claims (same building, same campaign) in `docs/model_card.md` |
| 10 | Research output | this repository: README, preregistration, tables, figures, model and data cards; venue: ACM WiSec / IEEE TIFS |
| 11 | Robustness of the claim | seeds (2 networks per family), 5 folds, seen vs unseen receivers, same day vs a week later, 1 vs 4 packets, RIS and noise, the locked test at entirely new receivers and devices (H4: where the claim could reverse) |
| 12 | Recommendation and depth | the selection rule traces the consequential choice (fusion or not) from the tracks' contradiction through a matched follow-up to the deployed system; `docs/negative_results.md` traces every abandoned idea to its notebook |
| 13 | Independent reproduction | one script per step, configs with hashes stored next to every result, resumable Colab notebooks, a stated rerun tolerance, unit tests, a synthetic smoke test |
