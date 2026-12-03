# BRISC: real measured RIS channels for E33

BRISC is the public measured RIS dataset used here.
- Zenodo [10.5281/zenodo.18714621](https://zenodo.org/records/18714621), CC BY 4.0; paper [arXiv 2602.21102](https://arxiv.org/abs/2602.21102).
- 5.53 GHz Wi-Fi CSI with 242 subcarriers.
- A 256-element 1-bit RIS with about 10,000 configurations.
- 9 transmitter positions.

| file | what it does |
|---|---|
| `brisc_prepare.py` | Downloads positions 1-4 (2.2 GB each) and keeps 256 random RIS states common to all of them. Writes `brisc_s2.npz` (16.5 MB): the enrolled channel is the mean of the early frames, and the later frames are kept as attempts. |
| `brisc_challenge_response.py` | Channel-only check: measured channels only, no radios. |

**E33** (`experiments/10_new_experiments/092_E33_brisc_y_equals_hx_plus_n.py`) computes y = Hx + n:
- x is a real ORACLE recording;
- H is a real BRISC channel: 16 adjacent subcarriers = 5 MHz, which is ORACLE's band;
- y goes through the study's own receiver and final system.

```
python brisc/brisc_prepare.py --positions 1,2,3,4 --out /content/drive/MyDrive/brisc_s2.npz
E33_FRAMES=256 E33_WIN=1 BRISC_NPZ=/content/drive/MyDrive/brisc_s2.npz python -m oracle_auth run --only E33
```
Needs the raw ORACLE recordings (not replay). About 15 min of setup, then 17 min.

**Result (256 frames, seed 33): secret RIS states stop a perfect hardware clone that the fingerprint cannot.**

| check | genuine | clone, other place | clone, pre-distorting |
|---|---|---|---|
| fingerprint only | 92.2 % | 89.1 % | 82.8 % |
| + fixed (default) RIS state | 87.5 % | 45.3 % | 82.8 % |
| + 1 / 2 / 4 secret states | 92.2 / 90.6 / 91.4 % | 40.6 / 35.9 / 21.9 % | 23.4 / 15.6 / 14.1 % |

- Twins (3123D58 / 3123D79) and look-alike radios are accepted 0 % already by the fingerprint.
- A real RIS channel lowers GAR from 92 % to 71-82 % (the flattest state is best); strangers stay at about 0 %.

**Measured:** the radios (ORACLE), the channels and the RIS (BRISC).

**Modelled:**
- the combination y = Hx + n;
- the attackers: a perfect hardware clone at another BRISC position, which may pre-distort for the default state.

**Limits:**
- the carriers differ (2.45 vs 5.53 GHz);
- 4 positions in one room;
- attempts are seconds after enrolment;
- about 64 attempts per attacker column (about ±5 points);
- one seed.

**All runs:** the effect did not appear at 64 frames. All three runs are in `results/new_experiments/E33_all_runs.md`.
