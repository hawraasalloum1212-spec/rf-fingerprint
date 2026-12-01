# Locked test access log

Every freeze, download and evaluation of the locked test is appended here automatically.

| time | event | detail |
|---|---|---|
| 2026-12-01T18:41:19 | MANIFEST | 16 receivers, 11+12 new transmitters, 16.6 GB (4.21 GB test day) |
| 2026-12-01T20:47:11 | FREEZE | selected system: crnn_plda |
| 2026-12-01T18:49:08 | MANIFEST | 16 receivers, 11+12 new transmitters, 16.6 GB (4.21 GB test day) (row copied by hand from that Colab run's log, see the note below) |
| 2026-12-01T20:55 | NOTE (by hand) | Notebook 03 was run past "Stop here" on Colab at 18:49:08 to 18:49:18 UTC (20:49 local), in a runtime that still held an older clone (commit 269e921, before the freeze was pushed). `lockbox_index.py` ran again and wrote a manifest identical to the committed one except its `created` time (that copy was not used). `lockbox_download.py` and `run_lockbox.py` were refused by `verify_freeze` (no `FROZEN.json` in that clone): no file of the locked receivers was downloaded or read. The notebooks now update an old clone and skip the index step after the freeze. Times: rows written on Colab are UTC, rows written on the laptop are UTC+2. |
| 2026-12-01T18:53:18 | MANIFEST | 16 receivers, 11+12 new transmitters, 16.6 GB (4.21 GB test day) (copied by hand from the Colab run below) |
| 2026-12-01T18:53:24 | DOWNLOAD enrollment and reference days | 48 files (copied by hand from the Colab run below) |
| 2026-12-01T18:53:31 | EVALUATE | frozen 2026-12-01T20:47:11 git 269e921ac81625534556b41246a48003de3b2236 (copied by hand from the Colab run below) |
| 2026-12-01T21:05 | NOTE (by hand) | Colab run at 18:53 UTC on commit 55ef7ca (frozen code unchanged), but with an old copy of notebook 03 whose index cell is not skipped after the freeze: `lockbox_index.py` wrote a manifest identical to the committed one except `created`. The download passed the freeze check and stopped at its first file (11-10, 2021_03_01, not the test day): Google Drive refused it ("Too many users have viewed or downloaded this file recently"). Nothing was downloaded (the `parts` folder on Drive is empty). `run_lockbox.py` passed the freeze check, logged EVALUATE, then stopped because no locked-test cache existed: no system was scored and no result file was written. The locked test is therefore still unread and unscored. |
| 2026-12-01T19:02:23 | DOWNLOAD enrollment and reference days | 48 files |
| 2026-12-01T19:03:06 | DOWNLOAD via the Drive API (notebook 03 cell) | 64 files, all days |
| 2026-12-01T19:10:18 | DOWNLOAD enrollment and reference days | 48 files |
| 2026-12-01T19:12:03 | DOWNLOAD test day | 16 files |
| 2026-12-01T19:14:21 | EVALUATE | frozen 2026-12-01T20:47:11 git 269e921ac81625534556b41246a48003de3b2236 |
| 2026-12-01T19:20:05 | RESULT | fold 0: crnn_plda EER m=1 0.0734 |
| 2026-12-01T19:25:28 | RESULT | fold 1: crnn_plda EER m=1 0.0691 |
| 2026-12-01T19:30:31 | RESULT | fold 2: crnn_plda EER m=1 0.0668 |
| 2026-12-01T19:35:50 | RESULT | fold 3: crnn_plda EER m=1 0.0697 |
| 2026-12-01T19:40:54 | RESULT | fold 4: crnn_plda EER m=1 0.0717 |
