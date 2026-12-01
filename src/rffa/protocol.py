"""Evaluation protocol: device folds, receivers, days, enrollment templates and trials.

Design (PREREGISTRATION.md, section 3):
* Device-disjoint folds. In each fold 30 devices are never trained on: 15 are enrolled and claimed, 15 are attackers
  that are never enrolled. 120 devices train the networks (Hawraa nb 13: "unseen devices claimed").
* Days: 2021_03_01 and 03_08 train; 03_15 is the enrollment day (also a training day for training devices, arm T3 of
  Hawraa nb 16); 03_23 is the week-later test day, never used for training, templates, thresholds or centering.
* Receivers: 14 training receivers, 4 held-out receivers never trained on.
* Templates are built at the receiver that verifies the device (Hawraa nb 27, Zahraa nb 34) from two sessions:
  the first 10 packets of the enrollment-day cell and the first 10 of the 03_08 cell (Hawraa nb 13, Zahraa nb 34).
  The first 20 enrollment-day packets and first 10 second-session packets of EVERY cell are reserved and are never
  used as queries, so no query can sit inside any template variant.
* Four protocols: {same day, week later} x {seen receivers, unseen receivers}. The main number is the mean of the two
  week-later protocols.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PROTOCOLS = {
    "same-day/seen-rx": ("enroll_day", "train_rx"),
    "same-day/unseen-rx": ("enroll_day", "held_rx"),
    "week/seen-rx": ("test_day", "train_rx"),
    "week/unseen-rx": ("test_day", "held_rx"),
}
MAIN = ["week/seen-rx", "week/unseen-rx"]


@dataclass
class Slots:
    """Trial definitions. The query packets of a trial are drawn later (draw_queries), so the same trial can be
    scored with or without the quality check and with 1 or m packets."""
    actual: np.ndarray
    claim: np.ndarray
    rx: np.ndarray
    day: np.ndarray
    label: np.ndarray
    seed: np.ndarray

    def __len__(self):
        return len(self.actual)

    @staticmethod
    def build(rows):
        if not rows:
            z = np.zeros(0, np.int64)
            return Slots(z, z, z, z, z, z)
        a = np.asarray(rows, np.int64)
        return Slots(*(a[:, i] for i in range(6)))

    def concat(self, other):
        return Slots(*(np.concatenate([getattr(self, f), getattr(other, f)]) for f in ("actual", "claim", "rx", "day", "label", "seed")))


@dataclass
class Plan:
    claimed: np.ndarray
    attackers: np.ndarray
    variants: dict                     # name -> {"where": matched|pooled, "parts": [[day, n], ...]}
    templates: dict                    # name -> {(claim, rx or -1): packet indices}
    reserved: np.ndarray               # bool (N,): packets that can never be queries
    slots: dict                        # protocol -> Slots
    cal: Slots                         # calibration impostors (thresholds)
    look: dict                         # protocol -> Slots (look-alike attackers)
    ref_by_rx: dict                    # rx -> unlabeled reference packets (centering, quality check)
    days: dict = field(default_factory=dict)
    rx_sets: dict = field(default_factory=dict)

    def template_idx(self, variant: str, claim: int, rx: int) -> np.ndarray | None:
        key = (int(claim), int(rx)) if self.variants[variant]["where"] == "matched" else (int(claim), -1)
        return self.templates[variant].get(key)


@dataclass
class Fold:
    k: int
    train_devs: np.ndarray
    fit_devs: np.ndarray
    val_devs: np.ndarray
    train_rx: np.ndarray
    held_rx: np.ndarray
    fit_rx: np.ndarray
    val_rx: np.ndarray
    fit_idx: np.ndarray                # stage 1 training packets
    train_idx: np.ndarray              # final training packets
    val: dict                          # stage 1 validation trials (epoch selection)
    plan: Plan
    bank_idx: np.ndarray               # training-device packets for the PLDA back-end
    days: dict


# ---------------------------------------------------------------------- devices, receivers, folds
def day_sets(cfg) -> dict:
    d = cfg["data"]
    return {"train_days": list(d["train_days"]), "enroll_day": int(d["enroll_day"]), "test_day": int(d["test_day"]),
            "second_day": int(d["train_days"][-1])}


def receiver_split(ds, cfg):
    held = ds.rx_index(cfg["data"]["held_rx"])
    train = np.setdiff1d(np.arange(len(ds.rx_names)), held)
    return train, np.sort(held)


def eligible_devices(ds, cfg) -> np.ndarray:
    """Devices with at least min_per_day packets on every day (Hawraa nb 03)."""
    nd = len(ds.dates)
    cnt = np.zeros((len(ds.tx_names), nd), np.int64)
    np.add.at(cnt, (ds.tx, ds.day), 1)
    return np.flatnonzero((cnt >= cfg["data"]["min_per_day"]).all(1))


def device_folds(ds, cfg) -> list[np.ndarray]:
    elig = eligible_devices(ds, cfg)
    perm = np.random.default_rng(cfg["protocol"]["fold_seed"]).permutation(elig)
    return [np.sort(f) for f in np.array_split(perm, cfg["protocol"]["n_folds"])]


def reserved_mask(ds, cfg) -> np.ndarray:
    D = day_sets(cfg)
    p = cfg["protocol"]
    return ((ds.day == D["enroll_day"]) & (ds.k < p["enroll_first"])) | ((ds.day == D["second_day"]) & (ds.k < p["enroll_second"]))


# ---------------------------------------------------------------------- templates
def make_templates(ds, claimed, rxs_all, train_rx, variants, reserved, seed):
    """Templates of every variant for every claimed device and receiver.
    matched: the first n packets of the (device, receiver, day) cell for each part.
    pooled: n random reserved packets of that day over the training receivers (one template per device, key rx = -1)."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, v in variants.items():
        T = {}
        for c in claimed:
            if v["where"] == "matched":
                for r in rxs_all:
                    parts = []
                    for day, n in v["parts"]:
                        cell = ds.cell(c, r, day)
                        if len(cell) < n:
                            parts = None
                            break
                        parts.append(cell[:n])
                    if parts:
                        T[(int(c), int(r))] = np.concatenate(parts)
            else:
                parts = []
                for day, n in v["parts"]:
                    cand = np.concatenate([ds.cell(c, r, day) for r in train_rx] + [np.zeros(0, np.int64)])
                    cand = cand[reserved[cand]]
                    if len(cand) < n:
                        parts = None
                        break
                    parts.append(np.sort(rng.choice(cand, n, replace=False)))
                if parts:
                    T[(int(c), -1)] = np.concatenate(parts)
        out[name] = T
    return out


def usable_links(plan_templates, variants, claimed, rxs_all) -> set:
    """(claim, rx) pairs where every template variant exists, so every variant is scored on identical trials."""
    ok = set()
    for c in claimed:
        for r in rxs_all:
            if all(((int(c), int(r)) if v["where"] == "matched" else (int(c), -1)) in plan_templates[name]
                   for name, v in variants.items()):
                ok.add((int(c), int(r)))
    return ok


# ---------------------------------------------------------------------- trials
def query_pool(ds, reserved, t, r, d):
    cell = ds.cell(t, r, d)
    return cell[~reserved[cell]]


def make_slots(ds, reserved, claimed, attackers, usable, day, rxs, per_link, min_pool, rng):
    """Genuine trials: per_link per usable (claimed device, receiver). As many impostor trials: a random attacker heard at a
    random receiver claims a random claimed device that is enrolled at that receiver."""
    rows = []
    for c in claimed:
        for r in rxs:
            if (int(c), int(r)) in usable and len(query_pool(ds, reserved, c, r, day)) >= min_pool:
                for _ in range(per_link):
                    rows.append((c, c, r, day, 1, rng.integers(2 ** 31)))
    n_gen = len(rows)
    claim_at = {int(r): [int(c) for c in claimed if (int(c), int(r)) in usable] for r in rxs}
    att_rx = [(int(a), int(r)) for a in attackers for r in rxs
              if claim_at[int(r)] and len(query_pool(ds, reserved, a, r, day)) >= min_pool]
    if att_rx and n_gen:
        pick = rng.integers(len(att_rx), size=n_gen)
        for i in pick:
            a, r = att_rx[i]
            rows.append((a, rng.choice(claim_at[r]), r, day, 0, rng.integers(2 ** 31)))
    return Slots.build(rows)


def make_cal_slots(ds, reserved, impostors, claimed, usable, day, rxs, n, min_pool, rng):
    """Calibration impostors: packets of known (training) devices on the enrollment day claiming the claimed devices.
    Only impostor scores set a threshold (Hawraa nb 11, 24: these thresholds hold a week later)."""
    claim_at = {int(r): [int(c) for c in claimed if (int(c), int(r)) in usable] for r in rxs}
    pairs = [(int(a), int(r)) for a in impostors for r in rxs if claim_at[int(r)] and len(query_pool(ds, reserved, a, r, day)) >= min_pool]
    rows = []
    for i in rng.integers(len(pairs), size=n):
        a, r = pairs[i]
        rows.append((a, rng.choice(claim_at[r]), r, day, 0, rng.integers(2 ** 31)))
    return Slots.build(rows)


def hw_centroids(ds, devs, days) -> np.ndarray:
    """Device centroids of the standardised hardware measurements on the given days (model-independent look-alikes, nb 09)."""
    H = np.zeros((len(ds.tx_names), ds.hw.shape[1]), np.float32)
    m = np.isin(ds.day, days)
    sample = np.flatnonzero(m)
    sample = sample[:: max(1, len(sample) // 200000)]
    F = np.nan_to_num(np.asarray(ds.hw[np.sort(sample)], np.float64))
    mu, sd = F.mean(0), F.std(0) + 1e-6
    for d in devs:
        idx = np.flatnonzero(m & (ds.tx == d))
        idx = idx[:: max(1, len(idx) // 500)]
        H[d] = ((np.nan_to_num(np.asarray(ds.hw[idx], np.float64)) - mu) / sd).mean(0)
    return H


def make_look_slots(ds, reserved, claimed, attackers, usable, day, rxs, near, per, min_pool, H, rng):
    rows = []
    for c in claimed:
        d2 = ((H[attackers] - H[c]) ** 2).sum(1)
        for a in attackers[np.argsort(d2)[:near]]:
            for r in rxs:
                if (int(c), int(r)) in usable and len(query_pool(ds, reserved, a, r, day)) >= min_pool:
                    for _ in range(per):
                        rows.append((a, c, r, day, 0, rng.integers(2 ** 31)))
    return Slots.build(rows)


def reference_by_rx(ds, devs, days, n_per_rx, seed) -> dict:
    """Unlabeled packets of known devices on training days at every receiver (receiver centering, quality check)."""
    rng = np.random.default_rng(seed)
    m = np.isin(ds.tx, devs) & np.isin(ds.day, days)
    out = {}
    for r in range(len(ds.rx_names)):
        ii = np.flatnonzero(m & (ds.rx == r))
        out[r] = np.sort(rng.choice(ii, min(n_per_rx, len(ii)), replace=False)) if len(ii) else ii
    return out


def draw_queries(ds, plan: Plan, slots: Slots, m: int, ok: np.ndarray | None = None) -> np.ndarray:
    """Query packets (n, m) of every trial, -1 rows where the trial cannot be made.
    ok: packets that pass the quality check. A failing packet is replaced by another passing packet of the same link
    ("ask again", Hawraa nb 29), so a trial is lost only if its link has fewer than m passing packets."""
    Q = -np.ones((len(slots), m), np.int64)
    pools = {}
    for i in range(len(slots)):
        key = (slots.actual[i], slots.rx[i], slots.day[i])
        if key not in pools:
            p = query_pool(ds, plan.reserved, *key)
            pools[key] = p if ok is None else p[ok[p]]
        p = pools[key]
        if len(p) >= m:
            Q[i] = np.random.default_rng(slots.seed[i]).choice(p, m, replace=False)
    return Q


# ---------------------------------------------------------------------- one fold of the development data
def build_plan(ds, cfg, claimed, attackers, known, train_rx, held_rx, seed) -> Plan:
    p = cfg["protocol"]
    D = day_sets(cfg)
    reserved = reserved_mask(ds, cfg)
    rxs_all = np.sort(np.concatenate([train_rx, held_rx]))
    templates = make_templates(ds, claimed, rxs_all, train_rx, p["variants"], reserved, seed + 1)
    usable = usable_links(templates, p["variants"], claimed, rxs_all)
    rng = np.random.default_rng(seed + 2)
    min_pool = max(p["m_list"])
    rx_of = {"train_rx": train_rx, "held_rx": held_rx}
    slots, look = {}, {}
    H = hw_centroids(ds, attackers, D["train_days"]) if ds.hw is not None else None
    if H is not None:
        H[claimed] = hw_centroids(ds, claimed, D["train_days"])[claimed]
    for name, (dkey, rkey) in PROTOCOLS.items():
        slots[name] = make_slots(ds, reserved, claimed, attackers, usable, D[dkey], rx_of[rkey], p["slots_per_link"], min_pool, rng)
        if H is not None:
            look[name] = make_look_slots(ds, reserved, claimed, attackers, usable, D[dkey], rx_of[rkey], p["look_near"],
                                         p["look_slots"], min_pool, H, rng)
    cal = make_cal_slots(ds, reserved, known, claimed, usable, D["enroll_day"], train_rx, p["cal_slots"], min_pool, rng)
    ref = reference_by_rx(ds, known, D["train_days"], cfg["backend"]["ref_per_rx"], seed + 3)
    plan = Plan(claimed=np.sort(claimed), attackers=np.sort(attackers), variants=p["variants"], templates=templates,
                reserved=reserved, slots=slots, cal=cal, look=look, ref_by_rx=ref, days=D,
                rx_sets={"train_rx": train_rx, "held_rx": held_rx})
    check_plan(ds, plan, known)
    return plan


def check_plan(ds, plan: Plan, known) -> None:
    """Leakage guards (run on every build)."""
    unseen = np.concatenate([plan.claimed, plan.attackers])
    assert not np.isin(known, unseen).any(), "a training device is also an unseen device"
    assert not np.isin(plan.claimed, plan.attackers).any(), "a claimed device is also an attacker"
    for v in plan.templates.values():
        for idx in v.values():
            assert plan.reserved[idx].all(), "a template packet is not reserved, it could be a query"
            assert np.isin(ds.tx[idx], plan.claimed).all()
    test_day = plan.days["test_day"]
    for v in plan.templates.values():
        for idx in v.values():
            assert not (ds.day[idx] == test_day).any(), "a template uses the test day"


def fold_devices(ds, cfg, k: int):
    """(claimed, attackers, training devices) of fold k."""
    p = cfg["protocol"]
    folds = device_folds(ds, cfg)
    unseen = folds[k]
    perm = np.random.default_rng(p["fold_seed"] + 700 + k).permutation(unseen)
    return np.sort(perm[:p["n_claimed"]]), np.sort(perm[p["n_claimed"]:]), np.setdiff1d(np.concatenate(folds), unseen)


def build_lockbox_plan(ds, cfg, claimed, attackers, known, seed: int) -> Plan:
    """The locked test: every receiver of the lockbox cache is new; one protocol, the week-later test day."""
    p = cfg["protocol"]
    D = day_sets(cfg)
    reserved = reserved_mask(ds, cfg)
    rx_all = np.arange(len(ds.rx_names))
    variants = {"two": p["variants"]["two"]}
    templates = make_templates(ds, claimed, rx_all, rx_all, variants, reserved, seed + 1)
    usable = usable_links(templates, variants, claimed, rx_all)
    rng = np.random.default_rng(seed + 2)
    min_pool = max(p["m_list"])
    slots = {"lockbox/week": make_slots(ds, reserved, claimed, attackers, usable, D["test_day"], rx_all, p["slots_per_link"], min_pool, rng)}
    H = hw_centroids(ds, np.concatenate([claimed, attackers]), [D["train_days"][-1], D["enroll_day"]])
    look = {"lockbox/week": make_look_slots(ds, reserved, claimed, attackers, usable, D["test_day"], rx_all, p["look_near"],
                                            p["look_slots"], min_pool, H, rng)}
    cal = make_cal_slots(ds, reserved, known, claimed, usable, D["enroll_day"], rx_all, p["cal_slots"], min_pool, rng)
    ref = reference_by_rx(ds, known, D["train_days"], cfg["backend"]["ref_per_rx"], seed + 3)
    plan = Plan(claimed=np.sort(claimed), attackers=np.sort(attackers), variants=variants, templates=templates, reserved=reserved,
                slots=slots, cal=cal, look=look, ref_by_rx=ref, days=D, rx_sets={"train_rx": rx_all, "held_rx": np.zeros(0, np.int64)})
    check_plan(ds, plan, known)
    return plan


def build_fold(ds, cfg, k: int) -> Fold:
    p = cfg["protocol"]
    D = day_sets(cfg)
    claimed, attackers, train_devs = fold_devices(ds, cfg, k)
    unseen = np.concatenate([claimed, attackers])
    train_rx, held_rx = receiver_split(ds, cfg)
    rv = np.random.default_rng(p["fold_seed"] + 11 + 13 * k)
    val_devs = np.sort(rv.choice(train_devs, int(round(p["val_dev_frac"] * len(train_devs))), replace=False))
    fit_devs = np.setdiff1d(train_devs, val_devs)
    val_rx = np.sort(rv.choice(train_rx, p["n_val_rx"], replace=False))
    fit_rx = np.setdiff1d(train_rx, val_rx)
    tdays = D["train_days"] + [D["enroll_day"]]
    fit_idx = np.flatnonzero(np.isin(ds.tx, fit_devs) & np.isin(ds.rx, fit_rx) & np.isin(ds.day, tdays))
    train_idx = np.flatnonzero(np.isin(ds.tx, train_devs) & np.isin(ds.rx, train_rx) & np.isin(ds.day, tdays))
    assert not np.isin(ds.tx[train_idx], unseen).any() and not np.isin(ds.rx[train_idx], held_rx).any()
    assert not (ds.day[train_idx] == D["test_day"]).any(), "the test day is in the training data"

    # stage-1 validation (Hawraa nb 18): validation devices enrolled on the first training day at fit receivers,
    # queried on the second training day at the validation receivers
    rr = np.random.default_rng(p["fold_seed"] + 12 + 13 * k)
    d_enr, d_q = D["train_days"][0], D["train_days"][-1]
    enroll = {}
    for d in val_devs:
        ii = np.flatnonzero((ds.tx == d) & (ds.day == d_enr) & np.isin(ds.rx, fit_rx))
        if len(ii) >= 20:
            enroll[int(d)] = np.sort(rr.choice(ii, 20, replace=False))
    claimable = np.array(sorted(enroll))
    gq, gc = [], []
    for d in claimable:
        pool = np.flatnonzero((ds.tx == d) & (ds.day == d_q) & np.isin(ds.rx, val_rx))
        if len(pool):
            g = rr.choice(pool, min(300, len(pool)), replace=False)
            gq.append(g)
            gc.append(np.full(len(g), d))
    gq, gc = np.concatenate(gq), np.concatenate(gc)
    allp = np.flatnonzero(np.isin(ds.tx, claimable) & (ds.day == d_q) & np.isin(ds.rx, val_rx))
    iq = rr.choice(allp, len(gq), replace=len(allp) < len(gq))
    ic = rr.choice(claimable, len(gq))
    clash = ds.tx[iq] == ic
    while clash.any():
        ic[clash] = rr.choice(claimable, int(clash.sum()))
        clash = ds.tx[iq] == ic
    val = {"enroll": enroll, "q": np.concatenate([gq, iq]), "claim": np.concatenate([gc, ic]).astype(np.int64),
           "label": np.r_[np.ones(len(gq)), np.zeros(len(iq))].astype(np.int64)}

    plan = build_plan(ds, cfg, claimed, attackers, train_devs, train_rx, held_rx, seed=p["fold_seed"] + 1000 * (k + 1))
    rb = np.random.default_rng(p["fold_seed"] + 31 + k)
    bank = []
    n_b = cfg["backend"]["bank_per_device_day"]
    for d in train_devs:
        for dy in tdays:
            ii = np.flatnonzero((ds.tx == d) & (ds.day == dy) & np.isin(ds.rx, train_rx))
            if len(ii):
                bank.append(rb.choice(ii, min(n_b, len(ii)), replace=False))
    return Fold(k=k, train_devs=train_devs, fit_devs=fit_devs, val_devs=val_devs, train_rx=train_rx, held_rx=held_rx,
                fit_rx=fit_rx, val_rx=val_rx, fit_idx=fit_idx, train_idx=train_idx, val=val, plan=plan,
                bank_idx=np.sort(np.concatenate(bank)), days=D)


def fold_summary(ds, fold: Fold) -> dict:
    pl = fold.plan
    return {
        "fold": fold.k, "train_devices": len(fold.train_devs), "fit_devices": len(fold.fit_devs), "val_devices": len(fold.val_devs),
        "claimed": [ds.tx_names[i] for i in pl.claimed], "attackers": [ds.tx_names[i] for i in pl.attackers],
        "train_rx": [ds.rx_names[i] for i in fold.train_rx], "held_rx": [ds.rx_names[i] for i in fold.held_rx],
        "val_rx": [ds.rx_names[i] for i in fold.val_rx], "train_packets": int(len(fold.train_idx)), "fit_packets": int(len(fold.fit_idx)),
        "trials": {k: {"genuine": int(v.label.sum()), "impostor": int((v.label == 0).sum())} for k, v in pl.slots.items()},
        "calibration_trials": int(len(pl.cal)), "look_alike_trials": {k: int(len(v)) for k, v in pl.look.items()},
        "templates": {k: len(v) for k, v in pl.templates.items()},
    }
