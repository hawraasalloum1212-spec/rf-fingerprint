# Data card

| | ManyTx (development) | full WiSig release (locked test) | BRISC (RIS) |
|---|---|---|---|
| content | 150 WiFi transmitters, 18 receivers, 4 days (2021_03_01, 03_08, 03_15, 03_23) | 174 transmitters, 41 receivers, same days | measured channel through an RIS, many configurations, 242 subcarriers |
| packets | 50 per (transmitter, receiver, day), 256 samples at 25 Msps, raw (`eq 0`) | `per_link` = 50 first packets per link kept | per-configuration mean responses (`brisc_pos1_config_means.npz`) |
| source | Hanna et al., IEEE Access 2022; `ManyTx.pkl.zip` | WiSig Google Drive files via `wisig-subset-creation` index | BRISC dataset (Zahraa nb 01) |
| used for | training, validation, development folds, selection | the locked test only, after the freeze | the RIS constraint |
| preparation | `scripts/prepare_data.py`: flat cache, 94 measurements, audit (`results/data_audit.json`) | `scripts/lockbox_download.py`: sha256 of each file in the access log | `src/rffa/ris.py` |
| labels | transmitter id from the capture (no annotation) | same | — |
| personal data | none (lab radios) | none | none |

**Known properties (from the tracks' EDA).** No NaN, all-zero, clipped or duplicated packets (Hawraa nb 02, Zahraa nb 21).
The two equalization settings hold different packets (Hawraa nb 01). The receiver is identifiable from the packets far
more easily than the transmitter (87.7 % vs 8.7 % across receivers), so every split is by device, receiver and day.
About 7 to 10 % of packets are not clean preambles (late or odd captures; Zahraa nb 48), which the quality check handles.
