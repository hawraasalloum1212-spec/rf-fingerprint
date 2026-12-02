# Data

Two ways to run the pipeline (see the main README).

**1. Replay (fast, no raw data).** `data/bundle/` holds:
- `manifest.csv`: radio serial, distance (ft) and run of each of the 352 recordings;
- `diag.csv`: the preamble/frame-detection check computed on the raw recordings;
- `environment.json` and `checksums.csv`: the package versions and the SHA-256 of every bundle file;
- `cache/`: the saved per-frame traits. Not in git: download `oracle_cache.zip` from the release and unzip it here, so you get `data/bundle/cache/*.npz`.

**2. Full run from the raw recordings.** Download the ORACLE dataset `KRI-16Devices-RawData` (16 USRP X310 transmitters, 11 distances from 2 to 62 ft, 2 runs, over the air, IEEE 802.11a; Sankhe et al., INFOCOM 2019) from the dataset's official page. Then either put it on Google Drive (it is found automatically in Colab) or set `ORACLE_RAW=/path/to/KRI-16Devices-RawData`.
