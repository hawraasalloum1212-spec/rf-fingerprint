# Results

Everything here comes from running this repository in Google Colab on the raw ORACLE recordings. Nothing was edited by hand.

| Folder | What it holds | Made by |
|---|---|---|
| `paper/` | every result table of the report (108 CSVs) | the full run: 79 stages, 75.6 min |
| `paper/X2_reproduction_check.csv` | each table recomputed and compared with the report's table | the `verify` stage: **107/107 MATCH, largest difference 0** |
| `new_experiments/` | E25-E34 tables (16 CSVs + `E33_all_runs.md`) | `--only E25,...,E32`: 18.5 min; E33 and E34 were run separately: E33 17.4 min (`logs/089_E33.log`), E34 in `logs/090_E34.log` |
| `figures/` | every figure (PNG, named after the stage that drew it) | both runs |
| `logs/` | the printed output of every stage (`NNN_<stage>.log`) | both runs |
| `logs/run_summary_full_run.csv` | status and seconds of each of the 79 stages | full run |
| `logs/run_summary_new_experiments.csv` | the same for N0 and E25-E32 | second run |

Note: the two runs numbered their logs separately, so `080_N0.log` (second run) and `080_verify.log` (full run) share a number.

## Verdicts of the new experiments (pass bars fixed before running)

| Experiment | Verdict | Main number |
|---|---|---|
| E25 margin / step-up vs strangers | FAIL | at the same GAR a stricter threshold does better |
| E26 anchor-relative fingerprint | FAIL | closest-stranger acceptance 13.9 % vs 4.0 % without the anchor |
| E27 drift subspace -> distance | FAIL | SNR already carries the distance (4.56 vs 4.61 ft error) |
| E28 security-constrained shrinking | FAIL | accuracy-based shrinking doubles the closest-stranger acceptance |
| E29 competitor elimination | FAIL | 2.6-2.9 traits per radio, but no single trait separates 3123D58 from 3123D79 |
| E30 certified early rejection | **PASS** | 72-79 % of strangers rejected before the IQ stage, zero decisions changed |
| E31 linkage, per-device key | **PASS** | linkage 12.5 % (chance 6.2 %), scores preserved exactly |
| E31 linkage, DPGO | FAIL | about 40 % still linked |
| E32 per-group gates vs spoofing | FAIL / inconclusive | fewer copies accepted, but genuine acceptance drops 87.8 -> 69.4 % |
| E33 secret RIS challenges vs clones (measured BRISC channels) | result (pilot, no pass bar) | clone 89 % -> 22 %, pre-distorting clone 83 % -> 14 %, genuine 92 % -> 91 % (256 frames; all runs in `new_experiments/E33_all_runs.md`) |
| E34 stage-wise key: exactness | **PASS** | every early rejection and decision preserved (error 1e-12); the E31 key breaks the bound (error 8128) |
| E34 stage-wise key: linkage | FAIL | 13.1 % vs bar 12.5 % (E31 key 15.6 %, chance 6.2 %) |
