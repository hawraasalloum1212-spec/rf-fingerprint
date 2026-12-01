import numpy as np
import pytest

from rffa.backend import PLDA


def test_plda_separates_classes():
    rng = np.random.default_rng(0)
    centers = rng.normal(0, 1, (40, 16))
    y = np.repeat(np.arange(40), 50)
    X = centers[y] + 0.3 * rng.normal(0, 1, (len(y), 16))
    p = PLDA().fit(X, y, dim=12)
    A = p.basis(centers[:10] + 0.3 * rng.normal(0, 1, (10, 16)))
    same = p.llr(A, p.basis(centers[:10]), np.full(10, 20), 1)
    diff = p.llr(A, p.basis(centers[10:20]), np.full(10, 20), 1)
    assert (same > diff).mean() > 0.9


def test_freeze_detects_changes(tmp_path, monkeypatch):
    import rffa.lockbox as lb

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "configs").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "PREREGISTRATION.md").write_text("plan\n")
    monkeypatch.setattr(lb, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(lb, "LOCK_DIR", tmp_path / "lockbox")
    monkeypatch.setattr(lb, "FROZEN", tmp_path / "lockbox" / "FROZEN.json")
    monkeypatch.setattr(lb, "MANIFEST", tmp_path / "lockbox" / "manifest.json")
    monkeypatch.setattr(lb, "ACCESS_LOG", tmp_path / "lockbox" / "ACCESS_LOG.md")
    with pytest.raises(PermissionError):
        lb.verify_freeze()                                   # closed before the freeze
    (tmp_path / "lockbox").mkdir()
    (tmp_path / "lockbox" / "manifest.json").write_text("{}")
    lb.freeze("test")
    lb.verify_freeze()                                       # open right after
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    with pytest.raises(PermissionError):
        lb.verify_freeze()                                   # closed again after any code change
    assert "FREEZE" in (tmp_path / "lockbox" / "ACCESS_LOG.md").read_text()
