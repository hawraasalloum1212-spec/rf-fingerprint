"""Small I/O helpers: a restricted unpickler for WiSig files, JSON that accepts numpy, atomic writes."""
from __future__ import annotations

import importlib
import json
import os
import pickle
from pathlib import Path

import numpy as np


class SafeUnpickler(pickle.Unpickler):
    """Loads WiSig pickles that hold only numpy arrays, lists, dicts and strings.

    A plain pickle can run arbitrary code; WiSig's files never need more than numpy's array
    reconstruction, so anything else is refused.
    """

    OK = {
        ("numpy", "dtype"), ("numpy", "ndarray"),
        ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
        ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.OK:
            raise pickle.UnpicklingError(f"refused {module}.{name}: not a plain numpy/list/dict pickle")
        if module == "numpy":
            return getattr(np, name)
        try:
            return getattr(importlib.import_module(module), name)
        except ImportError:
            alt = module.replace("numpy._core", "numpy.core") if "_core" in module else module.replace("numpy.core", "numpy._core")
            return getattr(importlib.import_module(alt), name)


def safe_pickle_load(path: str | Path):
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_default, allow_nan=True)
    os.replace(tmp, path)


def load_json(path: str | Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_npz(path: str | Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
