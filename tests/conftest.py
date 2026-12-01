import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    """A tiny synthetic dataset and a matching configuration (shared by the tests)."""
    from rffa.config import load_config
    from rffa.data import load_dataset
    from rffa.synthetic import make_synthetic

    d = tmp_path_factory.mktemp("synth")
    make_synthetic(d / "cache", n_tx=30, n_rx=6, per_cell=40, seed=1)
    cfg = load_config(ROOT / "configs" / "smoke.yaml",
                      [f"paths.cache_dir={(d / 'cache').as_posix()}", f"paths.out_dir={(d / 'out').as_posix()}",
                       'data.held_rx=["4-4", "5-5"]', "protocol.n_claimed=8", "protocol.enroll_first=20", "data.min_per_day=50"])
    return load_dataset(d / "cache"), cfg
