import numpy as np

from rffa import metrics as M


def test_eer_perfect_and_random():
    y = np.r_[np.ones(500), np.zeros(500)]
    assert M.eer(y, np.r_[np.ones(500), np.zeros(500)]) == 0.0
    rng = np.random.default_rng(0)
    assert abs(M.eer(y, rng.random(1000)) - 0.5) < 0.06


def test_eer_gaussian_matches_theory():
    # genuine N(d, 1), impostor N(0, 1): EER = Phi(-d / 2)
    from scipy.stats import norm

    rng = np.random.default_rng(1)
    d = 2.0
    s = np.r_[rng.normal(d, 1, 200000), rng.normal(0, 1, 200000)]
    y = np.r_[np.ones(200000), np.zeros(200000)]
    assert abs(M.eer(y, s) - norm.cdf(-d / 2)) < 0.003


def test_tar_and_threshold_consistent():
    rng = np.random.default_rng(2)
    imp, gen = rng.normal(0, 1, 100000), rng.normal(2, 1, 100000)
    thr = M.threshold_at_far(imp, 0.01)
    op = M.op_point(np.r_[np.ones(len(gen)), np.zeros(len(imp))], np.r_[gen, imp], thr)
    assert abs(op["FAR"] - 0.01) < 0.002
    assert abs(op["TAR"] - M.tar_at_far(np.r_[np.ones(len(gen)), np.zeros(len(imp))], np.r_[gen, imp], 0.01)) < 0.01


def test_auc_symmetry():
    y = np.r_[np.ones(100), np.zeros(100)]
    s = np.r_[np.arange(100) + 50, np.arange(100)].astype(float)
    assert abs(M.auc(y, s) + M.auc(y, -s) - 1) < 1e-9


def test_bootstrap_brackets_point_estimate():
    rng = np.random.default_rng(3)
    claim = np.repeat(np.arange(20), 100)
    y = np.tile(np.r_[np.ones(50), np.zeros(50)], 20)
    s = y * 1.5 + rng.normal(0, 1, len(y))
    b = M.device_bootstrap(y, s, claim, n_boot=200)
    e = M.eer(y, s)
    assert b["p05"] <= e <= b["p95"]
