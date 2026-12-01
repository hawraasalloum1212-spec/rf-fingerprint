"""WiSig data: a flat, memory-mapped cache of ManyTx (or of the locked-test files) and the Dataset view used everywhere.

Layout of a cache directory:
    X.npy        float32 (N, 256, 2) raw IQ packets (I, Q)
    meta.npz     tx, rx, day (int16) and k (int32, position of the packet inside its (tx, rx, day) cell)
    schema.json  tx_names, rx_names, dates, source
    hw.npy       float32 (N, 94) hardware measurements (features.py), added by scripts/prepare_data.py

Packets are stored sorted by (tx, rx, day, k), so every (tx, rx, day) cell is one contiguous block.
"""
from __future__ import annotations

import json
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np

from .io import safe_pickle_load


class Dataset:
    def __init__(self, X, tx, rx, day, k, tx_names, rx_names, dates, hw=None, source=""):
        self.X = X
        self.tx = np.asarray(tx, np.int64)
        self.rx = np.asarray(rx, np.int64)
        self.day = np.asarray(day, np.int64)
        self.k = np.asarray(k, np.int64)
        self.tx_names = list(tx_names)
        self.rx_names = list(rx_names)
        self.dates = list(dates)
        self.hw = hw
        self.source = source
        self.N = len(self.tx)
        assert len(X) == self.N, "packets and metadata differ in length"
        key = self.cell_key(self.tx, self.rx, self.day)
        assert np.all(np.diff(key) >= 0), "cache must be sorted by (tx, rx, day)"
        uk, start, cnt = np.unique(key, return_index=True, return_counts=True)
        self._cells = dict(zip(uk.tolist(), zip(start.tolist(), cnt.tolist())))

    # ------------------------------------------------------------------ cells
    def cell_key(self, t, r, d):
        return (np.asarray(t, np.int64) * 4096 + np.asarray(r, np.int64)) * 64 + np.asarray(d, np.int64)

    def cell(self, t: int, r: int, d: int) -> np.ndarray:
        """Indices of the packets of transmitter t at receiver r on day d, in capture order (empty if none)."""
        s = self._cells.get(int(self.cell_key(t, r, d)))
        return np.arange(s[0], s[0] + s[1]) if s else np.zeros(0, np.int64)

    def n_cell(self, t: int, r: int, d: int) -> int:
        s = self._cells.get(int(self.cell_key(t, r, d)))
        return s[1] if s else 0

    # ------------------------------------------------------------------ signals
    def iq(self, idx) -> np.ndarray:
        """Complex64 packets (n, 256), unit average power."""
        x = np.asarray(self.X[np.asarray(idx)], dtype=np.float32)
        c = (x[..., 0] + 1j * x[..., 1]).astype(np.complex64)
        return c / np.sqrt((np.abs(c) ** 2).mean(1, keepdims=True) + 1e-20).astype(np.float32)

    def rx_index(self, names) -> np.ndarray:
        return np.array([self.rx_names.index(n) for n in names], np.int64)

    def summary(self) -> str:
        return (f"{self.source}: {self.N} packets | {len(self.tx_names)} transmitters | {len(self.rx_names)} receivers | "
                f"days {self.dates}")


# ---------------------------------------------------------------------- build / load
def _find_pickle(path: Path, work: Path) -> Path:
    if path.suffix == ".pkl":
        return path
    work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".pkl")]
        assert names, f"no .pkl inside {path}"
        out = work / Path(names[0]).name
        if not out.exists():
            t0 = time.time()
            z.extract(names[0], work)
            extracted = work / names[0]
            if extracted != out:
                shutil.move(str(extracted), out)
            print(f"unzipped {names[0]} in {time.time() - t0:.0f} s")
    return out


def build_cache_from_manytx(zip_or_pkl: str | Path, cache_dir: str | Path, eq: int = 0, work_dir: str | Path = "/content/rffa_local/raw") -> Path:
    """Flatten WiSig's ManyTx pickle (data[tx][rx][date][eq] -> (n, 256, 2)) into a cache directory."""
    cache_dir = Path(cache_dir)
    if (cache_dir / "schema.json").exists():
        print(f"cache exists: {cache_dir}")
        return cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    pkl = _find_pickle(Path(zip_or_pkl), Path(work_dir))
    t0 = time.time()
    D = safe_pickle_load(pkl)
    print(f"loaded {pkl.name} in {time.time() - t0:.0f} s")
    txs, rxs, dates = [str(t) for t in D["tx_list"]], [str(r) for r in D["rx_list"]], [str(d) for d in D["capture_date_list"]]
    eqs = [int(e) for e in D["equalized_list"]]
    e = eqs.index(eq)
    data = D["data"]

    def get(i, j, d):
        try:
            a = data[i][j][d][e]
        except (IndexError, KeyError, TypeError):
            return None
        a = None if a is None else np.asarray(a)
        return a if a is not None and a.ndim == 3 and len(a) else None

    n_total = sum(len(a) for i in range(len(txs)) for j in range(len(rxs)) for d in range(len(dates)) if (a := get(i, j, d)) is not None)
    X = np.lib.format.open_memmap(cache_dir / "X.npy", mode="w+", dtype=np.float32, shape=(n_total, 256, 2))
    meta = {k: np.empty(n_total, np.int32) for k in ("tx", "rx", "day", "k")}
    p = 0
    for i in range(len(txs)):
        for j in range(len(rxs)):
            for d in range(len(dates)):
                a = get(i, j, d)
                if a is None:
                    continue
                n = len(a)
                X[p:p + n] = a.astype(np.float32)
                meta["tx"][p:p + n], meta["rx"][p:p + n], meta["day"][p:p + n] = i, j, d
                meta["k"][p:p + n] = np.arange(n)
                p += n
    X.flush()
    np.savez(cache_dir / "meta.npz", **meta)
    json.dump({"tx_names": txs, "rx_names": rxs, "dates": dates, "eq": eq, "source": "WiSig ManyTx"},
              open(cache_dir / "schema.json", "w"), indent=1)
    print(f"cache written: {n_total} packets, {len(txs)} transmitters, {len(rxs)} receivers, {len(dates)} days")
    return cache_dir


def write_cache(cache_dir: str | Path, X: np.ndarray, tx, rx, day, k, tx_names, rx_names, dates, source: str) -> Path:
    """Write arrays (already sorted by tx, rx, day, k) as a cache directory (used by the lockbox and the tests)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    order = np.lexsort((np.asarray(k), np.asarray(day), np.asarray(rx), np.asarray(tx)))
    np.save(cache_dir / "X.npy", np.asarray(X, np.float32)[order])
    np.savez(cache_dir / "meta.npz", tx=np.asarray(tx)[order], rx=np.asarray(rx)[order], day=np.asarray(day)[order], k=np.asarray(k)[order])
    json.dump({"tx_names": list(tx_names), "rx_names": list(rx_names), "dates": list(dates), "source": source},
              open(cache_dir / "schema.json", "w"), indent=1)
    return cache_dir


def load_dataset(cache_dir: str | Path, local_dir: str | Path | None = None, need_hw: bool = True) -> Dataset:
    """Open a cache. With local_dir, the packets are copied once to the fast local disk first (Colab)."""
    cache_dir = Path(cache_dir)
    src = cache_dir
    if local_dir is not None:
        local = Path(local_dir) / cache_dir.name
        local.mkdir(parents=True, exist_ok=True)
        for fn in ("X.npy", "meta.npz", "schema.json", "hw.npy"):
            if (cache_dir / fn).exists() and not (local / fn).exists():
                print(f"copying {fn} to local disk")
                shutil.copy(cache_dir / fn, local / fn)
        src = local
    schema = json.load(open(src / "schema.json"))
    meta = np.load(src / "meta.npz")
    X = np.load(src / "X.npy", mmap_mode="r")
    hw = None
    if (src / "hw.npy").exists():
        hw = np.load(src / "hw.npy", mmap_mode="r")
    elif need_hw:
        raise FileNotFoundError(f"{src / 'hw.npy'} missing: run scripts/prepare_data.py first")
    return Dataset(X, meta["tx"], meta["rx"], meta["day"], meta["k"], schema["tx_names"], schema["rx_names"], schema["dates"],
                   hw=hw, source=schema.get("source", str(cache_dir)))
