# Locked test access log

Every freeze, download and evaluation of the locked test is appended here automatically.

| time | event | detail |
|---|---|---|
| 2026-12-01T18:41:19 | MANIFEST | 16 receivers, 11+12 new transmitters, 16.6 GB (4.21 GB test day) |
| 2026-12-01T20:47:11 | FREEZE | selected system: crnn_plda |
| 2026-12-01T18:49:08 | MANIFEST | 16 receivers, 11+12 new transmitters, 16.6 GB (4.21 GB test day) (row copied by hand from that Colab run's log, see the note below) |
| 2026-12-01T20:55 | NOTE (by hand) | Notebook 03 was run past "Stop here" on Colab at 18:49:08 to 18:49:18 UTC (20:49 local), in a runtime that still held an older clone (commit 269e921, before the freeze was pushed). `lockbox_index.py` ran again and wrote a manifest identical to the committed one except its `created` time (that copy was not used). `lockbox_download.py` and `run_lockbox.py` were refused by `verify_freeze` (no `FROZEN.json` in that clone): no file of the locked receivers was downloaded or read. The notebooks now update an old clone and skip the index step after the freeze. Times: rows written on Colab are UTC, rows written on the laptop are UTC+2. |
