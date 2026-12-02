# Notes from the original notebook


---

The explanations written in the notebook, in their original order.


---

# ORACLE — RF-fingerprint **authentication** notebook

**Identification** asks *"which of the 16 radios is this?"* (accuracy, F1).
**Authentication** asks *"this device claims to be radio X — accept or reject?"* The claimed radio's score is compared
with a threshold; the threshold is **always fixed on the 38 ft validation recordings** and then applied unchanged to
the test distances (8, 20, 32, 44, 56 ft) and to 62 ft.

| Section | Question | Main numbers |
|---|---|---|
| 1-5 | Receiver, channel removal, transmitter traits, configuration chosen on 38 ft (same as the paper notebook) | accuracy, AUC, EER, GAR, FAR |
| **A1** | How does the system behave at strict thresholds? | GAR, FRR, FAR at 1 % / 0.1 % / 0.01 %, twin attacker, worst pair |
| **A2** | **Is the most dangerous attacker the same at every distance?** All 240 attacker-target pairs at every distance | pair acceptance per distance, worst case over distances, rank agreement with 38 ft |
| **A3** | **Registered / stranger / impostor** (section 7 of the previous version): guests are let in as guests, impostors are blocked | full access, guest, blocked |

**Why A2.** If a system is tested only at one distance (say 38 ft), the designer sees one "strongest attacker" and may
conclude the system is secure once that attacker is rejected. At another distance (e.g. 62 ft) a *different* device
can become the most successful impersonator. We already saw this in the operating-point table: the strongest pair at
8-56 ft was *3123D79 as 3123D58*, at 62 ft it was *3123EFE as 3123D79*. A2 therefore evaluates **every**
attacker-target pair **at every distance** and reports the worst case over distances.

Nothing is chosen on test data. 62 ft has been inspected many times during development, so 62 ft numbers are
exploratory. Run all cells top to bottom; features are loaded from Drive if they were computed before.


---

## 1. IEEE 802.11a preamble and the frame detector — checked on the real recordings first
If frames cannot be found reliably, the notebook stops here and says so (the filter needs the known preamble).


---

## 2. The filter + channel-free features for every recording (weak recordings get the robust finder)


---

## 3. Did the filter remove the distance? — stability of every feature across all recordings
ICC = share of the variance (across recordings) explained by the radio. 1 = pure radio property, 0 = changes with the
recording/distance as much as between radios. The filter works if the channel-free features have **high** ICC and the
channel shape |H(k)| has **low** ICC.


---

## 4. Evaluation of the three scenarios
Representations: **channel-free** (all traits), **channel-free without CFO**, **CFO only**, **before filter**
(frame-aligned raw features) and **channel shape |H|** (control: should identify the place, not the radio).
Classifiers: LDA, logistic regression, and **your gallery idea** (one stored reference per enrolled recording,
standardised + mean-centred, cosine similarity, best-matching reference wins). Verification: every radio claims every
other radio's identity; thresholds at the 38 ft EER point.


---

## 5. Paper tables — one configuration per scenario, chosen on 38 ft only
For each scenario: the representation (among the non-control ones), classifier and number of frames with the highest
**validation** accuracy (ties → fewer frames). Then: S3b (62 ft never enrolled), per-distance accuracy, and figures.


---

## A1. Operating points: FRR and FAR at strict thresholds, twin attacker, worst pair
Thresholds: the EER point and FAR = 1 %, 0.1 %, 0.01 % on the 38 ft validation impostor scores. "val-strongest pair" =
the attacker a careful designer would pick by looking at 38 ft only; compare it with the real worst pair on test.


---

## A2. All attacker-target pairs at every distance
For every distance separately (38 ft = validation, 8-56 ft = never enrolled, 62 ft = never enrolled, weakest) every
radio claims every other radio's identity (16 x 15 = 240 pairs).
* **acceptance** of a pair = share of the attacker's decisions accepted as the claimed radio at a fixed threshold
* **mean claim score** of a pair = average score the system gives the attacker for the claimed identity. It ranks pairs
  even when nothing is accepted, and has better resolution than acceptance (only a few decisions per pair per distance).

Outputs: (1) per-distance summary, (2) does the 38 ft strongest attacker stay the strongest? (rank correlation and
top-10 overlap with 38 ft), (3) acceptance of the dangerous pairs at every distance, (4) worst case over distances for
every pair, (5) most dangerous attacker of every claimed radio at every distance, (6) heatmaps.


---

## A3. Registered device, stranger, or impostor? (guest access instead of rejection)
Three kinds of device can show up:

| Who | Example | What the system should do |
|---|---|---|
| **registered** radio claiming **its own** identity | your laptop | **full access** |
| **stranger** — a radio never enrolled | a friend's phone | **guest access** (flagged as new, *not* blocked) |
| **impostor** — any radio claiming a registered identity that is **not its own** | an attacker pretending to be your laptop | **blocked** |

The fingerprint alone cannot tell a friend from an attacker; **the claim does**. Rule (no approval step):
1. **New-device check:** distance from the probe to the nearest registered radio (Mahalanobis, covariance fitted on
   enrollment data only). Too far -> **new device -> guest access**.
2. Otherwise the probe is identified as the nearest registered radio: claim = identity -> **full access**;
   claim != identity -> **impostor -> blocked**.

How it is tested without cheating: 8 folds; in each, 12 radios are registered, 2 **development strangers** set the
new-device threshold on 38 ft (at most 5 % of them may be mistaken for registered), and 2 **different strangers** are
tested. Reported for S2 (new recording at an enrolled place), S3 **per test distance**, and 62 ft (enrolled 2-50 ft).
* `registered_full_access` (should be high) · `registered_sent_to_guest` (owner treated as new — inconvenient, not unsafe)
* `impostor_full_access_random` / `_twin` (registered radio claiming another registered identity; should be ~0)
* `stranger_guest` (should be high) · `stranger_impostor_full_access` (stranger claiming a registered identity; should be ~0)
* `auroc_registered_vs_stranger` (how well the new-device score separates registered radios from strangers)
* `impostor_full_access_worst_pair` / `stranger_impostor_full_access_worst_pair`: the **strongest attacker is searched
  again at every test distance** (every registered attacker x every claimed radio, and every stranger x every claimed
  radio); the per-fold table shows whether the worst attacker changes from one distance to the next.


---

## A3c. Registered / stranger / impostor — **consistent with A1/A2** (corrected A3, original A3 kept as baseline)
**Why a corrected version.** The original A3 used its own Gaussian model (Ledoit-Wolf, no priors) and accepted a claim
when the claimed radio was the nearest one. A1/A2 use scikit-learn LDA and accept a claim when the claimed-identity
score exceeds a threshold set at 1 % FAR on 38 ft. A3c uses **the same model and the same claim rule as A1/A2**; only the
extra question "is this a device we have never seen?" gets its own threshold, because only strangers can calibrate it.

| | original A3 (baseline) | **A3c corrected** |
|---|---|---|
| model, refit per fold on the 12 registered radios | own Gaussian (Ledoit-Wolf) | **same LDA as A1/A2** (lsqr, shrinkage auto, same features, standardization, packet count) |
| claim check | claimed radio = nearest radio | **claimed-identity LDA score >= tau_claim**, tau_claim = 1 % FAR of registered-radio impostor claims at 38 ft, per fold |
| known-device check | Mahalanobis (own model) <= tau_new | **Mahalanobis from the same fitted LDA** (its class means and covariance) <= tau_new |
| tau_new | <= 5 % of development strangers at 38 ft look registered | same rule |
| full access | known **and** claim check | known **and** claim check |
| not known | guest | guest |
| known, claim fails | blocked | **rejected (blocked)** |

**Same evaluation for both:** identical folds (12 registered / 2 development strangers / 2 test strangers, disjoint),
recordings, packet groups, random claims and twin claims; both rules are scored on the very same decisions.
**Twin attacker:** the registered radio with the closest CFO, computed only from the enrollment recordings of that fold
and scenario, excluding the radio itself (checked by assertion; the cell also counts how often this differs from the
CFO-twin rule used earlier). **Leakage guards:** development strangers are never in LDA training, test strangers are
never used for any threshold, and the LDA is checked to be numerically identical to the A1/A2 `fit_model`.
Thresholds are fixed before the test scores are computed; nothing is changed afterwards.


---

## A4. Fixing the dangerous pairs: identity-consistent verification with a margin and a "step-up" second look
A1/A2 accept a claim when the **claimed radio's score** is above the threshold — even if another radio scores almost
as high. Look-alike radios (e.g. 3123D79 / 3123D58) both score high, so they pass for each other. Rules compared (all
thresholds fixed on 38 ft, nothing chosen on test):
* **R0** current rule: claimed score >= tau (1 % FAR on 38 ft)
* **R1** + the claimed radio must be the **best-matching** radio (identity-consistent)
* **R2** + **margin**: best score - second-best score >= delta. delta is set on 38 ft so that at most 2 % of
  *genuine* validation decisions fall below it (a usability budget, not tuned on any attacker)
* **R3** = R2 + **step-up**: a decision that passes R1 but is too close to call is not accepted; the receiver listens
  twice as long (2n packets, same recording) and decides again with R2 at 2n. Still too close -> guest/not accepted.
Reported per distance: GAR, pooled FAR, **worst pair**, number of pairs ever accepted, and how often step-up is needed.


---

## How to report the authentication results
* **Decision rule and threshold:** claimed-radio score vs a threshold fixed on 38 ft (EER point or a target FAR).
* **A1:** GAR / FRR / FAR at 1 % and 0.1 % FAR, twin attacker, worst pair; say which FAR targets the 38 ft validation
  set can resolve (0.01 % cannot).
* **A2:** per-distance pair analysis — report the worst case **over distances** for every pair, the rank agreement
  with 38 ft, and that the most dangerous attacker of a radio can change with distance. This is the argument that a
  security evaluation at a single distance is insufficient.
* **A3:** three-way decision — registered radios get full access, strangers get guest access, impostors are blocked;
  per distance, with 62 ft reported separately as the limiting condition.
* **Limitations:** 16 identical-model radios, one indoor site, few decisions per pair per distance (coarse pair rates),
  62 ft inspected during development (exploratory).
