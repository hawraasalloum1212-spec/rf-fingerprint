# BRISC-derived RIS responses

`brisc_pos1_config_means.npz` is the only BRISC data that the WiSig pipeline reads (`scripts/run_ris.py`, through
`src/rffa/ris.py`). It is committed here so that the RIS experiment can be rerun without downloading BRISC.

**Source.** M. Piana, G. A. Alghisi, A. V. Guglielmi, G. Perin, F. Gringoli, S. Tomasin, "BRISC: A Dataset of Channel
Measurements With a Reconfigurable Intelligent Surface at 5 GHz", Zenodo, 2026,
[doi:10.5281/zenodo.18714621](https://doi.org/10.5281/zenodo.18714621).

**License.** BRISC is published under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
This file is a derived work: per-configuration means of the measured channels, computed by us. The BRISC authors did not
produce or review it. Changes: only position 1 (log antenna) is used, and each RIS configuration's frames are averaged
(details below).

**How it was made.** [`archive/Zahraa/01_EDA_ORACLE_BRISC.ipynb`](../../archive/Zahraa/01_EDA_ORACLE_BRISC.ipynb),
setup cells and Part B (cells 30 to 45). Those cells download `antennaLog_pos1.mat` (2.2 GB) and
`configurations_10000.mat` (10.9 MB) from the Zenodo record and write this file. Running them again rebuilds it.

**Contents** (`numpy.load`, no pickled objects):

| array | type, shape | meaning |
|---|---|---|
| `conf_ids` | int64, (10000,) | RIS configuration ids (index into BRISC's `configurations_10000.mat`) |
| `H_k` | complex64, (10000, 242) | mean measured channel of each configuration over BRISC's 242 subcarriers |
| `H_ref` | complex64, (242,) | reference channel; `ris.py` uses `H_k / H_ref` as the RIS response |
| `frames_per_conf` | int64, (10000,) | number of frames averaged for each configuration |

**Integrity.** SHA-256 `c299cba9f83a2d15e63f78e1d73e8d298a703902b1a9bda9ac569cb9475e4dcc`. This is byte-for-byte the file the committed RIS results were computed from
(`eda_outputs/brisc_pos1_config_means.npz` in the authors' data folder).
