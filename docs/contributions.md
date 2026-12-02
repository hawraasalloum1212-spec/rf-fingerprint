# Contributions

This repository is the result of merging two project tracks: Hawraa Salloum's notebooks (`archive/Hawraa`, 01–30) and
Zahraa Salloum's notebooks (`archive/Zahraa`, 01–68). Each track developed its own pipeline. The pipeline in `src/` and
`scripts/` combines the parts of both, and scores both tracks' designs on one protocol to settle the point on which
they disagreed (`docs/research_problem.md`). Every design choice in `src/` cites the notebook it comes from, so
authorship can be traced. Commit authorship is in `git log`.

| part | origin | contributor(s) |
|---|---|---|
| WiSig EDA, evaluation protocol, CRNN with hardware branch, grouped batches, TGn augmentation, PLDA, matched enrollment, calibrated thresholds, per-receiver quality check | `archive/Hawraa` notebooks 01–30 | Hawraa Salloum |
| ORACLE reproduction, RIS emulation (BRISC), spectrum CNN, cross-day loss, quality check, non-ML baseline, copy attack, explainability, edge deployment, CNN + CRNN fusion | `archive/Zahraa` notebooks 01–68 | Zahraa Salloum |
| merged pipeline (`src/`, `scripts/`, `notebooks/`), preregistration, locked test, results: built by merging the two tracks' notebooks | both archives | Hawraa Salloum, Zahraa Salloum |
| post-hoc analysis of the locked test (`analysis/analyze_lockbox.py`, `results/lockbox_analysis.*`), conditions of use in `docs/model_card.md`, manuscript (`docs/paper.md`) | written after the locked test, from committed result files | Hawraa Salloum |
| *pending: Aya Oueidat's part will be added here* | | Aya Oueidat |
