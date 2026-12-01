"""Leakage guards: the evaluation units are separated the way PREREGISTRATION.md says."""
import numpy as np

from rffa.protocol import build_fold, draw_queries, fold_devices


def test_devices_disjoint(synth):
    ds, cfg = synth
    seen = set()
    for k in range(cfg["protocol"]["n_folds"]):
        cl, at, tr = fold_devices(ds, cfg, k)
        assert not set(cl) & set(at)
        assert not (set(cl) | set(at)) & set(tr)
        assert not (set(cl) | set(at)) & seen, "a device is unseen in two folds"
        seen |= set(cl) | set(at)


def test_training_never_sees_test_units(synth):
    ds, cfg = synth
    f = build_fold(ds, cfg, 0)
    unseen = np.r_[f.plan.claimed, f.plan.attackers]
    for idx in (f.fit_idx, f.train_idx, f.bank_idx):
        assert not np.isin(ds.tx[idx], unseen).any()
        assert not (ds.day[idx] == f.days["test_day"]).any()
    assert not np.isin(ds.rx[f.train_idx], f.held_rx).any()
    assert not np.isin(ds.tx[f.fit_idx], f.val_devs).any() and not np.isin(ds.rx[f.fit_idx], f.val_rx).any()


def test_queries_never_in_templates(synth):
    ds, cfg = synth
    f = build_fold(ds, cfg, 0)
    tmpl = np.concatenate([i for v in f.plan.templates.values() for i in v.values()])
    for name, sl in f.plan.slots.items():
        Q = draw_queries(ds, f.plan, sl, 4)
        q = Q[Q >= 0]
        assert len(q) > 0
        assert not np.isin(q, tmpl).any(), name
        ok = Q[:, 0] >= 0
        assert (ds.tx[Q[ok, 0]] == sl.actual[ok]).all() and (ds.rx[Q[ok, 0]] == sl.rx[ok]).all() and (ds.day[Q[ok, 0]] == sl.day[ok]).all()
        assert ((sl.label == 1) == (sl.actual == sl.claim)).all()
        assert np.isin(sl.actual[sl.label == 0], f.plan.attackers).all(), "impostors must be unseen attackers"


def test_matched_templates_at_the_receiver(synth):
    ds, cfg = synth
    f = build_fold(ds, cfg, 0)
    for (c, r), idx in f.plan.templates["two"].items():
        assert (ds.rx[idx] == r).all() and (ds.tx[idx] == c).all()
        assert sorted(set(ds.day[idx])) == sorted({2, 1})


def test_quality_gate_only_removes(synth):
    ds, cfg = synth
    f = build_fold(ds, cfg, 0)
    sl = f.plan.slots["week/seen-rx"]
    ok = np.ones(ds.N, bool)
    ok[::3] = False
    Q = draw_queries(ds, f.plan, sl, 1, ok)
    assert ok[Q[Q >= 0]].all()
