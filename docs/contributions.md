# Contributions

This repository holds three project tracks. Two of them work on WiSig: Hawraa Salloum's notebooks (`archive/Hawraa`,
01–30) and Zahraa Salloum's notebooks (`archive/Zahraa`, 01–68), merged into the pipeline at the repository root. The
third, Aya Oueidat's, is a separate study on the ORACLE dataset in `oracle/` (see the root README, "Third track").
Each WiSig track developed its own pipeline. The pipeline in `src/` and
`scripts/` combines the parts of both, and scores both tracks' designs on one protocol to settle the point on which
they disagreed (`docs/research_problem.md`). Every design choice in `src/` cites the notebook it comes from, so
authorship can be traced. Commit authorship is in `git log`.

| part | origin | contributor(s) |
|---|---|---|
| WiSig EDA, evaluation protocol, CRNN with hardware branch, grouped batches, TGn augmentation, PLDA, matched enrollment, calibrated thresholds, per-receiver quality check | `archive/Hawraa` notebooks 01–30 | Hawraa Salloum |
| ORACLE reproduction, RIS emulation (BRISC), spectrum CNN, cross-day loss, quality check, non-ML baseline, copy attack, explainability, edge deployment, CNN + CRNN fusion | `archive/Zahraa` notebooks 01–68 | Zahraa Salloum |
| merged pipeline (`src/`, `scripts/`, `notebooks/`), preregistration, locked test, results: built by merging the two tracks' notebooks | both archives | Hawraa Salloum, Zahraa Salloum |
| post-hoc analysis of the locked test (`analysis/analyze_lockbox.py`, `results/lockbox_analysis.*`), conditions of use in `docs/model_card.md`, manuscript (`docs/paper.md`) | written after the locked test, from committed result files | Hawraa Salloum |
| ORACLE track (`oracle/`): the IEEE 802.11a receiver that removes the channel, 11 transmitter traits and their stability (ICC), the authentication system and its 79 experiment stages (operating points, published baselines, deployment policies, open set and new radios, advanced verifiers, final untouched test Z2, spoofing and anti-spoofing, population drift transfer), the new experiments E25–E32, the stage runner and its `verify` reproduction check, the report `oracle/docs/report.pdf` | `oracle/` (commits by Aya Oueidat, `git log -- oracle`) | Aya Oueidat |
