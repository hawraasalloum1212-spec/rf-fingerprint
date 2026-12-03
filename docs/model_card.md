# Model card

**Intended use.** A second authentication factor at a WiFi access point: a packet claims a device identity, the system
accepts or rejects it, or asks for another packet when the quality check fails. Not intended as the only factor.

**Inputs.** 256 complex samples (10.24 µs) of the packet start at 25 Msps (the 802.11 short training field and the start
of the long one), and 94 measurements computed from them.

**Enrollment.** 20 packets at the receiver that will verify the device, from two sessions at least a week apart
(10 + 10; 5 + 5 is close, Hawraa nb 29).

**Operating point.** Thresholds are set from impostor scores of known devices only (no attacker data). Report the FAR
actually measured next to the promised one (`results/tables.md`). At the new receivers of the locked test the 1 %
threshold let through 1.89 ± 0.35 % of impostors: expect the real FAR to be about twice the promised one until the
threshold is re-estimated from impostors measured at that receiver.

## Conditions of use

Every number is `crnn_plda`, one packet, from `results/tables.md` (development, 5 folds), `results/lockbox/` (locked
test) and `results/lockbox_analysis.md`. TAR is the share of genuine packets accepted at 1 % FAR. Sd over folds is the
sample sd (ddof = 1).

| condition | evidence | measured | use? |
|---|---|---|---|
| Enrolled device of a known hardware population, receiver used in training | development, week later | EER 4.43 ± 0.70 %, TAR 87.4 % | **yes** |
| Same, new receiver of the same building | locked test, ManyTx devices | EER 5.27 ± 0.68 %, TAR 81.2 ± 6.2 % | **yes**, re-estimate the threshold at the receiver (see Operating point) |
| **Device of hardware never seen in development** | locked test, 11 new transmitters | EER 11.16 ± 0.99 %, **TAR 13.1 ± 5.1 %** | **no**: most genuine packets are refused. Hand the device to a human (manual approval) or retrain with that hardware. With cosine scoring instead of PLDA TAR is 38–41 %, still not usable alone. |
| RIS in the room, SNR 20 dB | BRISC responses on the development folds | EER 5.4–6.5 % on packets that pass; 85–92 % pass the check | **yes**; about 1 packet in 10 is asked again |
| RIS, SNR 10 dB | same | random/no configuration: only 28–31 % of packets pass, EER 11–14 % on those; adaptive (strongest) configuration: 80 % pass, EER 8.1 % | **only with the adaptive RIS configuration**, and expect 1 in 5 packets to be asked again; otherwise **no** |
| RIS, SNR 0 dB | same | no packet passes the check (EER on all packets 27–39 %) | **no**: the quality check refuses everything, which is the intended safe failure (nothing wrong is accepted, but the device cannot authenticate) |
| 8-bit edge deployment (CPU, one thread) | fold 0 | EER change +0.06 points, 1.5 MB per network; 8.6–10.4 ms per packet one at a time (slower than 32-bit, 5.0–7.1 ms), 1.6–1.9 ms in batches of 256 | **yes**, accuracy is unchanged; for one-at-a-time use keep 32-bit or batch packets |
| Attacker copying the claimed device's spectrum | development / locked test | strongest copy accepted 20.3 ± 4.0 % / 12.6 ± 2.1 % | **never as the only factor** |
| Moving device, other building, other capture campaign | not tested | — | **unknown**: do not use without a new test |

**Does the choice of `crnn_plda` hold under the RIS?** (`results/ris_ranking.md`, from `analysis/analyze_ris_ranking.py`)
Yes wherever the table above says "yes": it has the lowest EER of the eligible systems in every clean and 20 dB
condition, and it is level with `fusion_cos` at 10 dB with the adaptive RIS (8.30 vs 8.48 %). At 10 dB without the
adaptive RIS the ranking reverses: `fusion_cos` is 0.76 points lower with no RIS (4 of 5 folds) and 0.91 points lower
with the shape-only RIS (5 of 5 folds). At 0 dB `crnn_cos` is lowest,
but nothing passes the check. Both of those regimes are already marked "no", so the recommendation is unchanged. A
site that must work at 10 dB without an adaptive RIS should not rely on this ranking. The copy attack was not measured
under the RIS on WiSig. On ORACLE (E33, `docs/paper.md` §8), secret RIS states cut accepted clones from 89 % to 22 %
(pre-distorting clones from 83 % to 14 %) at about 91 % genuine acceptance. That is 64 decisions per cell, and the
effect appeared only at 256 frames per decision.

**When a human must act.** (1) A device whose hardware type was not in the development data: refuse automatic
enrollment and ask an operator. (2) A device that is asked again more than a few times in a row (quality check
failing, e.g. at low SNR): treat it as unavailable rather than lowering the threshold. (3) Any accepted packet that
grants more than network access: require a second factor (spoofing).

**Why the no-RIS row of the RIS table (4.92 %) differs from the main result (4.43 %).** Same networks, folds and trials;
the difference is how the quality check is applied. In the main evaluation (`draw_queries`, `src/rffa/protocol.py`)
a packet that fails the check is *replaced* by another passing packet of the same link ("ask again"), the
calibration impostors are checked the same way, and the EER is computed per protocol and averaged over the two week-later
protocols. `scripts/run_ris.py` must pass the packets through the RIS before the check, so it draws packets without the
check, scores them all, and then *drops* the failing ones and computes one EER pooled over both protocols. The two
columns are therefore different trial sets (fewer, and dropped by link quality) and a pooled rather than averaged EER.
Check that the RIS pipeline itself is faithful: its "all packets" column at no RIS equals the main result without the
check, fold by fold (5.77, 4.74, 8.01, 4.93, 7.46 %, `summary.json` `ris` vs `candidates` + `ablations` `check=none`).
Compare RIS rows only with each other, not with the main table.

## Known limits (state these with every number)
* One building, one capture campaign (March 2021), one hardware family (WiFi cards). The locked test adds new receivers
  and devices of the same campaign, not a new environment.
* **New hardware.** The PLDA scoring layer is learned from training devices and does not transfer to hardware outside
  that population: on the 11 never-seen transmitters it is worse than cosine scoring on the same embeddings for every
  backbone (`results/lockbox_analysis.md`, section C). These 11 radios are the same in every fold, so the size of the
  effect is uncertain.
* **The RIS is emulated, not deployed.** No RIS hardware was available. Tested packets are filtered through channel
  responses measured on a real RIS (BRISC, 10,000 configurations), with noise added for the SNR conditions. Effects
  of a real deployment were not tested: switching configuration during a packet, coupling with nearby objects,
  another room. The RIS rows of the conditions table are "a measured RIS channel applied to real packets", not a field
  trial.
* Static links. A moving device, or an attacker standing where the device stands and transmitting at its power, was not
  tested (Zahraa nb 53: the received strength is part of what the networks read).
* Spoofing: an attacker who copies the claimed device's spectrum is accepted far more often than an ordinary impostor
  (development: see the attack table). An attacker who knows the network and copies IQ-level features was not modelled.
* Look-alike devices are accepted several times more often than average devices at the same threshold.
* The quality check sends about 10 % of packets back; on unusual receivers more (the per-receiver check equalises this).

**Who could be harmed.** A legitimate device that is often rejected (its owner is locked out or asked repeatedly),
above all a device of a hardware type the system never saw; a network whose operator trusts the fingerprint alone
(spoofing). Per-device and per-receiver error tables (FRR and FAR at the 1 % threshold) are written by `run_cv.py` under
the key `fairness` of each development fold file, `<OUT_DIR>/rffa_runs/results/cv/fold<k>.json` (on the project Drive;
`report.py` does not copy them into `results/summary.json`).

**Data.** WiSig ManyTx and the full WiSig release (public, lab radios, no personal data). BRISC RIS measurements.

**Errata.** `results/tables.md` reports population sd (ddof = 0) because the frozen `scripts/report.py` uses
`np.nanstd`; the sample sd is √(5/4) ≈ 1.12 times larger (e.g. development EER 4.43 ± 0.70, not ± 0.62). Corrected
headline rows are in `results/lockbox_analysis.md`, section E. Means, paired tests and bootstrap intervals are not
affected.
