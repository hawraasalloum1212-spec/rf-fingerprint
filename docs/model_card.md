# Model card

**Intended use.** A second authentication factor at a WiFi access point: a packet claims a device identity, the system
accepts or rejects it, or asks for another packet when the quality check fails. Not intended as the only factor.

**Inputs.** 256 complex samples (10.24 µs) of the packet start at 25 Msps (the 802.11 short training field and the start
of the long one), and 94 measurements computed from them.

**Enrollment.** 20 packets at the receiver that will verify the device, from two sessions at least a week apart
(10 + 10; 5 + 5 is close, Hawraa nb 29).

**Operating point.** Thresholds are set from impostor scores of known devices only (no attacker data). Report the FAR
actually measured next to the promised one (`results/tables.md`).

**Known limits (state these with every number).**
* One building, one capture campaign (March 2021), one hardware family (WiFi cards). The locked test adds new receivers
  and devices of the same campaign, not a new environment.
* Static links. A moving device, or an attacker standing where the device stands and transmitting at its power, was not
  tested (Zahraa nb 53: the received strength is part of what the networks read).
* Spoofing: an attacker who copies the claimed device's spectrum is accepted far more often than an ordinary impostor
  (development: see the attack table). An attacker who knows the network and copies IQ-level features was not modelled.
* Look-alike devices are accepted several times more often than average devices at the same threshold.
* The quality check sends about 10 % of packets back; on unusual receivers more (the per-receiver check equalises this).

**Who could be harmed.** A legitimate device that is often rejected (its owner is locked out or asked repeatedly);
a network whose operator trusts the fingerprint alone (spoofing). Per-device and per-receiver error tables are in
`results/summary.json` (`fairness`).

**Data.** WiSig ManyTx and the full WiSig release (public, lab radios, no personal data). BRISC RIS measurements.
