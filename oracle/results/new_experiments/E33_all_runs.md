# E33: all runs, in the order they were made

Every run used the same code path (receiver, final system, thresholds from 38 ft); only the settings changed. All are reported so the final result can be judged with the others.

| run | frames per decision | attempts per radio | 64-frame or 256-frame | where |
|---|---|---|---|---|
| 1 | 64 | fast (2 test distances, 3 attacker attempts) | 64 | below |
| 2 | 64 | full (5 test distances, 4 attacker attempts) | 64 | below |
| 3 | 256 (the study's standard setting) | full + twin and look-alike attackers + saved-traits check row | 256 | `E33_fidelity.csv`, `E33_challenge_response.csv`, `../logs/089_E33.log` |

At 64 frames the secret RIS states did not lower the clone's acceptance (run 2: 60.9 % fingerprint only, 57.8 % with 4 secret states). At 256 frames they did (89.1 % / 82.8 % -> 21.9 % / 14.1 %). Run 3 also checks that E33 reproduces the study's own pipeline: 92.2 % GAR as recorded vs 88.2 % from the saved traits.

Channel-only check on BRISC (no radios, `brisc/brisc_challenge_response.py`, seed 0): static state: other place 0 %, pre-distorting 29.4 %; 1 secret state 0 % / 1.1 %; 2 and 4 secret states 0 % / 0 %; differential pairs 48-67 % / 0 % (the differential check fails on real channels). Genuine 97-100 %.

## Run 1 (64 frames, fast)
```
=== E33 (A) real ORACLE radios through REAL measured RIS channels (y = Hx + n), final system, 64 frames (%) ===
                      windows  median_snr_db  identification    GAR  FAR_any_other_radio
policy                                                                                  
as recorded (no RIS)       64          23.44           96.88  67.19                  0.0
RIS default state          64          18.82           84.38  65.62                  0.0
RIS random state           64          19.23           89.06  56.25                  0.0
RIS strongest state        64          23.31           90.62  56.25                  0.1
RIS flattest state         64          19.07           89.06  65.62                  0.0

=== E33 (B) challenge-response on REAL radios x REAL measured RIS channels: accepted (%) | 16 radios, 4 positions, 25 RIS states, attempts at 20 ft ===
                                            genuine  clone, other place  clone, other place, pre-distorting  other radio, right place
check                                                                                                                                
fingerprint only                              60.94               64.58                               56.25                       0.0
fingerprint + static (default state)          60.94               41.67                               56.25                       0.0
fingerprint + 1 secret state                  60.94               52.08                               33.33                       0.0
fingerprint + 2 secret states                 60.94               43.75                               22.92                       0.0
fingerprint + 4 secret states                 59.38               33.33                               12.50                       0.0
fingerprint + differential, 2 secret pairs    60.94               54.17                               45.83                       0.0
measured: radios (ORACLE), channels and RIS (BRISC). modelled: y = Hx + n and the attackers. carriers differ (2.45 vs 5.53 GHz).
[089] E33: ok in 5.1 min (log: results/logs/089_E33.log)
```
## Run 2 (64 frames, full)
```
=== E33 (A) real ORACLE radios through REAL measured RIS channels (y = Hx + n), final system, 64 frames (%) ===
                      windows  median_snr_db  identification    GAR  FAR_any_other_radio
policy                                                                                  
as recorded (no RIS)      158          21.10           87.97  56.33                 0.08
RIS default state         154          18.57           81.17  53.90                 0.17
RIS random state          158          19.17           79.75  47.47                 0.34
RIS strongest state       159          20.80           85.53  53.46                 0.13
RIS flattest state        160          19.04           85.62  53.12                 0.17

=== E33 (B) challenge-response on REAL radios x REAL measured RIS channels: accepted (%) | 16 radios, 4 positions, 49 RIS states, attempts at 20 ft ===
                                            genuine  clone, other place  clone, other place, pre-distorting  other radio, right place
check                                                                                                                                
fingerprint only                              64.06               67.19                               60.94                       0.0
fingerprint + static (default state)          61.72               40.62                               57.81                       0.0
fingerprint + 1 secret state                  64.06               59.38                               40.62                       0.0
fingerprint + 2 secret states                 63.28               62.50                               56.25                       0.0
fingerprint + 4 secret states                 64.06               62.50                               57.81                       0.0
fingerprint + differential, 2 secret pairs    61.72               31.25                               32.81                       0.0
measured: radios (ORACLE), channels and RIS (BRISC). modelled: y = Hx + n and the attackers. carriers differ (2.45 vs 5.53 GHz).
[089] E33: ok in 9.6 min (log: results/logs/089_E33.log)
```
