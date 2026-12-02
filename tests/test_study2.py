"""Second study (PREREGISTRATION_v2.md): adaptation, roles, leakage guards, bootstrap, selection, freeze. No torch."""
import copy

import numpy as np
import pytest

from rffa import study2 as S2
from rffa.backend import PLDA, NetView, l2n
from rffa.metrics import eer

MAN = {"new_claimed": ["tx20", "tx21", "tx22"], "new_attackers": ["tx23", "tx24", "tx25"]}


# ---------------------------------------------------------------------- PLDA adaptation
def _domains(seed=0, D=16):
    rng = np.random.default_rng(seed)
    c_tr, c_new = rng.normal(0, 1, (40, D)), rng.normal(0, 1, (12, D))
    nuis = np.zeros(D)
    nuis[5] = 1.0
    y_tr = np.repeat(np.arange(40), 40)
    X_tr = c_tr[y_tr] + 0.3 * rng.normal(0, 1, (len(y_tr), D))
    y_new = np.repeat(np.arange(12), 40)
    # never-seen hardware: a strong within-device nuisance direction the training devices never showed
    X_new = c_new[y_new] + 0.3 * rng.normal(0, 1, (len(y_new), D)) + 2.5 * rng.normal(0, 1, (len(y_new), 1)) * nuis
    return X_tr, y_tr, X_new, y_new


def test_adapted_with_zero_weight_is_plain_plda():
    X, y, Xe, ye = _domains()
    a, b = PLDA().fit(X, y, dim=12), PLDA().fit_adapted(X, y, Xe, ye, dim=12, alpha=0.0)
    q = X[:7]
    assert np.allclose(a.basis(q), b.basis(q)) and np.allclose(a.psi, b.psi)


def test_adaptation_helps_on_the_new_domain():
    X, y, Xe, ye = _domains()
    enr, qry = np.arange(len(ye)) % 40 < 20, np.arange(len(ye)) % 40 >= 20
    T = np.stack([Xe[enr & (ye == d)].mean(0) for d in range(12)])

    def eer_of(p):
        Bq = p.basis(Xe[qry])
        A = np.stack([p.basis(Xe[enr & (ye == d)]).mean(0) for d in range(12)])
        lab, sc = [], []
        for d in range(12):
            s = p.llr(Bq, np.repeat(A[d:d + 1], len(Bq), 0), np.full(len(Bq), 20), 1)
            lab.append(ye[qry] == d)
            sc.append(s)
        return eer(np.concatenate(lab), np.concatenate(sc))

    assert T.shape == (12, 16)
    plain = eer_of(PLDA().fit(X, y, dim=16))
    adapted = eer_of(PLDA().fit_adapted(X, y, Xe[enr], ye[enr], dim=16, alpha=1.0))
    assert adapted < plain


# ---------------------------------------------------------------------- roles and leakage
def test_roles():
    names = [f"tx{i}" for i in range(30)]
    dev = S2.roles(MAN, "dev", [0, 1], [2, 3], names)
    test = S2.roles(MAN, "test", [0, 1], [2, 3], names)
    assert dev["new"].tolist() == [20, 21, 22] and dev["excluded"].tolist() == [23, 24, 25]
    assert dev["attackers"].tolist() == [2, 3]                       # development: ManyTx attackers only
    assert test["new"].tolist() == [23, 24, 25] and test["excluded"].size == 0
    assert test["attackers"].tolist() == [2, 3, 20, 21, 22]          # test: the development transmitters join the attackers
    with pytest.raises(AssertionError):
        S2.roles(MAN, "dev", [0, 1], [2, 23], names)                # a test transmitter can never take part in development


# ---------------------------------------------------------------------- end to end on the synthetic dataset (fixed embeddings)
def _fake_views(ds, seed=0, D=16):
    rng = np.random.default_rng(seed)
    C = rng.normal(0, 1, (len(ds.tx_names), D))
    R = 0.3 * rng.normal(0, 1, (len(ds.rx_names), D))
    E = C[ds.tx] + R[ds.rx] + 0.5 * rng.normal(0, 1, (ds.N, D))
    idx = np.arange(ds.N)
    out = {}
    for n in ("crnn_s0", "crnn_s1", "spec_s0", "spec_s1"):
        e = l2n(E + 0.1 * rng.normal(0, 1, E.shape)).astype(np.float32)
        out[n] = NetView(n, None, ds, idx, {}, emb=e, rxm=np.zeros((len(ds.rx_names), D), np.float32))
    return out


@pytest.fixture(scope="module")
def scored(synth):
    from rffa.study2_run import make_plan, score_fold

    ds, cfg = synth
    cfg = copy.deepcopy(cfg)
    cfg["backend"]["plda_dim"] = 12
    train_devs = np.arange(8, 20)
    views = _fake_views(ds)
    bank = np.flatnonzero(np.isin(ds.tx, train_devs) & np.isin(ds.day, [0, 1, 2]))[::3]
    out = {}
    for phase in ("dev", "test"):
        R = S2.roles(MAN, phase, [0, 1, 2, 3], [4, 5, 6, 7], ds.tx_names)
        plan, need, _ = make_plan(ds, cfg, train_devs, R, 0, phase)
        alphas = {"crnn_plda_adapt": 0.0, S2.adapt_name(1.0): 1.0}
        out[phase] = (R, need) + score_fold(ds, ds, cfg, 0, phase, R, plan, need, views, views, bank, alphas, attack=False, log=lambda m: None)
    return out


def test_scoring_path(scored):
    R, need, res, trial, scores = scored["test"]
    assert set(scores) == {"crnn_cos", "crnn_plda", "fusion_cos", "crnn_plda_adapt", "crnn_plda_adapt@1"}
    assert np.allclose(scores["crnn_plda_adapt"], scores["crnn_plda"], equal_nan=True)     # weight 0 = the frozen PLDA
    g = res["systems"]["crnn_cos"]["groups"]
    assert g["new_hardware"]["n_devices"] == 3 and g["manytx"]["n_devices"] == 4
    assert np.isfinite(g["new_hardware"]["TAR@1%FAR"]) and res["roles"]["new_hardware_ids"] == [23, 24, 25]


def test_development_never_reads_a_test_transmitter(synth, scored):
    ds, _ = synth
    R, need, res, trial, _ = scored["dev"]
    assert not np.isin(ds.tx[need], [23, 24, 25]).any()
    assert not np.isin(trial["claim"], [23, 24, 25]).any() and not np.isin(trial["actual"], [23, 24, 25]).any()


def test_trials_roundtrip_and_report_logic(scored, tmp_path):
    R, need, res, trial, scores = scored["test"]
    S2.save_trials(tmp_path / "fold0_scores.npz", trial, scores)
    t = S2.load_trials(tmp_path / "fold0_scores.npz")
    assert np.allclose(t["scores"]["crnn_cos"], scores["crnn_cos"], equal_nan=True, atol=1e-6)
    folds = []
    for k in range(3):                                   # three pretend folds, with a measured attack
        f = copy.deepcopy(res)
        f["fold"] = k
        f["attack"] = {"systems": {n: {"strongest_accept": 0.2, "by_group": {"new_hardware": {"strongest_accept": 0.25},
                                                                              "manytx": {"strongest_accept": 0.15}}}
                                   for n in f["systems"]}}
        folds.append(f)
    S = S2.summarize(folds)
    cand = {n: S[n] for n in S if n in S2.CANDIDATES}
    sel = S2.select(cand, bar=0.30, guard_pts=2.0, margin_pts=2.0)
    assert sel["selected"] in S2.CANDIDATES and not sel["negative_security"]
    boot = S2.bootstrap_tar([t] * 3, list(cand), res["roles"]["new_hardware_ids"],
                            [("crnn_plda", "crnn_cos"), ("crnn_cos", "crnn_plda_adapt")], n_boot=50, seed=0)
    hyp = S2.hypotheses(cand, boot, sel, 0.30, 2.0)
    assert set(hyp) == {"H5", "H6", "H7", "H8"} and hyp["H7"]["holds"] is True   # weight 0: no change on ManyTx
    ch = S2.choose_alpha(folds, [1.0], 2.0, 0.30)
    assert ch["chosen_alpha"] in (1.0, "none")
    # a copy acceptance over the bar makes every candidate ineligible
    for f in folds:
        for n in f["attack"]["systems"]:
            f["attack"]["systems"][n]["by_group"]["new_hardware"]["strongest_accept"] = 0.5
    assert S2.select({n: S2.summarize(folds)[n] for n in cand}, 0.30, 2.0, 2.0)["negative_security"]


def test_bootstrap_pairs_are_paired():
    rng = np.random.default_rng(0)
    devs = np.arange(6)
    claim = np.repeat(devs, 200)
    label = np.tile(np.r_[np.ones(100), np.zeros(100)], 6).astype(int)
    good = np.where(label == 1, 3.0, 0.0) + rng.normal(0, 0.5, len(label))
    bad = rng.normal(0, 1, len(label))
    t = {"label": label, "claim": claim, "scores": {"a": bad, "b": good}}
    out = S2.bootstrap_tar([t, t], ["a", "b"], devs, [("a", "b")], n_boot=100, seed=1)
    p = out["pairs"]["b - a"]
    assert p["diff"] > 0.5 and p["p05"] > 0 and p["share_positive"] == 1.0


# ---------------------------------------------------------------------- the second study's own freeze
def test_study_freeze_is_separate(tmp_path, monkeypatch):
    import rffa.lockbox as lb

    for d in ("src", "configs", "scripts", "results"):
        (tmp_path / d).mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "PREREGISTRATION.md").write_text("plan 1\n")
    (tmp_path / "PREREGISTRATION_v2.md").write_text("plan 2\n")
    (tmp_path / "results" / "choice.json").write_text('{"chosen_alpha": 0.5}\n')
    monkeypatch.setattr(lb, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(lb, "LOCK_DIR", tmp_path / "lockbox")
    monkeypatch.setattr(lb, "FROZEN", tmp_path / "lockbox" / "FROZEN.json")
    monkeypatch.setattr(lb, "MANIFEST", tmp_path / "lockbox" / "manifest.json")
    monkeypatch.setattr(lb, "ACCESS_LOG", tmp_path / "lockbox" / "ACCESS_LOG.md")
    (tmp_path / "lockbox").mkdir()
    (tmp_path / "lockbox" / "manifest.json").write_text("{}")
    with pytest.raises(PermissionError):
        lb.verify_freeze(study="s2")
    lb.freeze("s2", study="s2", extra=["PREREGISTRATION_v2.md", "results/choice.json"])
    assert (tmp_path / "lockbox" / "s2" / "FROZEN.json").exists() and not (tmp_path / "lockbox" / "FROZEN.json").exists()
    lb.verify_freeze(study="s2")
    assert "FREEZE" in (tmp_path / "lockbox" / "s2" / "ACCESS_LOG.md").read_text()
    (tmp_path / "results" / "choice.json").write_text('{"chosen_alpha": 1.0}\n')        # the development choice is frozen too
    with pytest.raises(PermissionError):
        lb.verify_freeze(study="s2")
