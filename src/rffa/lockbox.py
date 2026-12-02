"""The locked final test ("lockbox") built from the full WiSig release.

Nothing here reads a signal of the locked test before the freeze:
    1. read_index()       WiSig's own index (packet COUNTS per transmitter, receiver and day; no signals)
    2. propose_manifest() which receivers, devices and files form the locked test (written to lockbox/manifest.json)
    3. freeze()           hashes of src/, configs/ and PREREGISTRATION.md -> lockbox/FROZEN.json (commit + tag it)
    4. download()         only after verify_freeze(): fetch the files, keep `per_link` packets per link, write a cache
    5. scripts/run_lockbox.py scores the frozen systems once and appends to lockbox/ACCESS_LOG.md

Locked test = test day 2021_03_23 at receivers outside ManyTx. No notebook of either track ever downloaded a test-day file
of those receivers (Hawraa nb 25 fetched only the three earlier days of 21 of them, and only the ManyTx transmitters'
packets). Claimed devices: each fold's unseen ManyTx devices, plus transmitters of the full release that are not in
ManyTx (never seen by anyone), split in half into claimed devices and attackers with a fixed seed.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from .config import REPO_ROOT
from .io import safe_pickle_load, save_json

LOCK_DIR = REPO_ROOT / "lockbox"
FROZEN = LOCK_DIR / "FROZEN.json"
MANIFEST = LOCK_DIR / "manifest.json"
ACCESS_LOG = LOCK_DIR / "ACCESS_LOG.md"
HASHED = ["src", "configs", "scripts", "PREREGISTRATION.md"]


# ---------------------------------------------------------------------- index (counts only)
def read_index(cfg, work_dir="/content/wisig-subset-creation"):
    work = Path(work_dir)
    if not (work / "data_summary.pkl").exists():
        subprocess.run(["git", "clone", "--depth", "1", cfg["lockbox"]["wisig_repo"], str(work)], check=True)
    S = safe_pickle_load(work / "data_summary.pkl")
    info = safe_pickle_load(work / "IdSig_info.pkl")[0]            # [0]: the non-equalized files
    return {"tx": [str(t) for t in S["tx_list"]], "rx": [str(r) for r in S["rx_list"]], "dates": [str(d) for d in S["capture_date_list"]],
            "count": np.asarray(S["mat_date"]), "files": info}        # count: (day, receiver, transmitter)


def propose_manifest(cfg, manytx_schema: dict, index: dict, fold_unseen: dict, seed: int = 2026) -> dict:
    """Choose the locked receivers and devices from counts only. fold_unseen: fold -> (claimed names, attacker names)."""
    lb = cfg["lockbox"]
    d = cfg["data"]
    TXm, RXm, DATES = manytx_schema["tx_names"], manytx_schema["rx_names"], manytx_schema["dates"]
    F_TX, F_RX, F_D = index["tx"], index["rx"], index["dates"]
    C = index["count"]
    day_of = {i: F_D.index(DATES[i]) for i in range(len(DATES))}
    need_days = sorted(set(d["train_days"]) | {d["enroll_day"], d["test_day"]})
    cand_rx = [r for r in F_RX if r not in RXm and all(r in index["files"].get(DATES[i], {}) for i in need_days)]

    def ok_link(t, r):
        ti, ri = F_TX.index(t), F_RX.index(r)
        c1, c2, c3 = (C[day_of[i], ri, ti] for i in (d["train_days"][-1], d["enroll_day"], d["test_day"]))
        return c1 >= 10 and c2 >= cfg["protocol"]["enroll_first"] and c3 >= lb["min_link"]

    new_tx = [t for t in F_TX if t not in TXm]
    usable_new = [t for t in new_tx if sum(ok_link(t, r) for r in cand_rx) >= lb["min_rx_per_device"]]
    perm = list(np.random.default_rng(seed).permutation(usable_new))
    new_claimed, new_attackers = sorted(perm[: len(perm) // 2]), sorted(perm[len(perm) // 2:])
    rx_use = [r for r in cand_rx if sum(ok_link(t, r) for t in TXm) >= 20]
    files = []
    for i in need_days:
        for r in rx_use:
            f = index["files"][DATES[i]][r]
            files.append({"date": DATES[i], "rx": r, "name": f["name"], "link": f["link"], "bytes": int(f["size"]),
                          "locked": i == d["test_day"]})
    per_fold = {}
    for k, (cl, at) in fold_unseen.items():
        per_fold[str(k)] = {"claimed_manytx": cl, "attackers_manytx": at,
                            "claimed_links": int(sum(ok_link(t, r) for t in cl for r in rx_use))}
    return {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "rule": "receivers outside ManyTx with files on days 0-3 and >=20 ManyTx links; claimed = fold-unseen ManyTx devices + half of the usable non-ManyTx transmitters",
        "receivers": rx_use, "dates": DATES, "days_needed": need_days, "test_day": DATES[d["test_day"]],
        "new_transmitters_all": new_tx, "new_claimed": new_claimed, "new_attackers": new_attackers, "per_fold": per_fold,
        "files": files, "total_GB": round(sum(f["bytes"] for f in files) / 1e9, 2),
        "locked_GB": round(sum(f["bytes"] for f in files if f["locked"]) / 1e9, 2),
        "link_table": {r: {"manytx_links": int(sum(ok_link(t, r) for t in TXm)), "new_links": int(sum(ok_link(t, r) for t in new_tx))} for r in rx_use},
        "sha256": {},
    }


# ---------------------------------------------------------------------- freeze
# A later study (PREREGISTRATION_v2.md) has its own freeze record and access log in lockbox/<study>/; study=None is the
# first locked test (lockbox/FROZEN.json, lockbox/ACCESS_LOG.md).
def _study_paths(study: str | None):
    if study is None:
        return LOCK_DIR, FROZEN, ACCESS_LOG
    d = LOCK_DIR / study
    return d, d / "FROZEN.json", d / "ACCESS_LOG.md"


def tree_hash(extra=()) -> dict:
    out = {}
    for item in list(HASHED) + list(extra):
        p = REPO_ROOT / item
        # generated files (byte code, the egg-info that `pip install -e .` writes into src/, notebook checkpoints) are not code
        files = [p] if p.is_file() else sorted(
            q for q in p.rglob("*") if q.is_file()
            and not any(s == "__pycache__" or s == ".ipynb_checkpoints" or s.endswith(".egg-info") for s in q.parts))
        for q in files:
            out[str(q.relative_to(REPO_ROOT)).replace(os.sep, "/")] = hashlib.sha256(q.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return out


def freeze(note: str = "", study: str | None = None, extra=()) -> dict:
    """extra: further files hashed with the code (a later study's preregistration and development choice)."""
    assert MANIFEST.exists(), "write lockbox/manifest.json first (scripts/lockbox_index.py)"
    for item in extra:
        assert (REPO_ROOT / item).exists(), f"{item} missing: it must exist before the freeze"
    _, frozen, _ = _study_paths(study)
    rec = {"frozen_at": dt.datetime.now().isoformat(timespec="seconds"), "note": note, "study": study, "hashed_extra": list(extra),
           "files": tree_hash(extra), "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    try:
        rec["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        rec["git_commit"] = None
    save_json(rec, frozen)
    log_access("FREEZE", note, study=study)
    return rec


def verify_freeze(study: str | None = None) -> dict:
    _, frozen, _ = _study_paths(study)
    if not frozen.exists():
        raise PermissionError("The locked test is closed: freeze the code first (scripts/freeze.py) after PREREGISTRATION.md is final."
                              if study is None else f"Study {study} is closed: freeze it first after its preregistration is final.")
    rec = json.load(open(frozen, encoding="utf-8"))
    now = tree_hash(rec.get("hashed_extra", []))
    changed = sorted(k for k in set(rec["files"]) | set(now) if rec["files"].get(k) != now.get(k))
    if changed:
        raise PermissionError("Code or configuration changed after the freeze, the locked test stays closed: " + ", ".join(changed[:10]))
    return rec


def log_access(event: str, detail: str = "", study: str | None = None) -> None:
    d, _, log = _study_paths(study)
    d.mkdir(parents=True, exist_ok=True)
    new = not log.exists()
    with open(log, "a", encoding="utf-8") as f:
        if new:
            head = ("# Locked test access log\n\nEvery freeze, download and evaluation of the locked test is appended here automatically.\n\n"
                    if study is None else
                    f"# Access log of the {study} test (PREREGISTRATION_v2.md)\n\nEvery development run, freeze, evaluation and result "
                    "of this study is appended here automatically.\n\n")
            f.write(head + "| time | event | detail |\n|---|---|---|\n")
        f.write(f"| {dt.datetime.now().isoformat(timespec='seconds')} | {event} | {detail} |\n")


# ---------------------------------------------------------------------- download (after the freeze only)
def download(cfg, manifest: dict, manytx_tx: list, locked: bool, log=print) -> Path:
    """Fetch the manifest's files (the earlier days when locked=False, the test day when locked=True)."""
    import gdown

    verify_freeze()                       # nothing of the locked receivers is read before the freeze, not even enrollment days
    log_access("DOWNLOAD " + ("test day" if locked else "enrollment and reference days"),
               f"{sum(f['locked'] == locked for f in manifest['files'])} files")
    lbdir = Path(cfg["paths"]["lockbox_dir"])
    raw = Path(cfg["paths"]["local_dir"]) / "lockbox_raw"
    parts = lbdir / "parts"
    for p in (raw, parts):
        p.mkdir(parents=True, exist_ok=True)
    keep = list(manytx_tx) + manifest["new_transmitters_all"]
    for f in manifest["files"]:
        if f["locked"] != locked:
            continue
        part = parts / f"{f['date']}_{f['rx']}.npz"
        if part.exists():
            continue
        out = raw / f"{f['date']}_{f['name']}"
        if not out.exists():
            gdown.download(f"https://drive.google.com/uc?id={f['link']}", str(out), quiet=True)
        h = hashlib.sha256(out.read_bytes()).hexdigest()
        ds = safe_pickle_load(out)
        nodes = [str(n) for n in ds["node_list"]]
        xs, ts, ks = [], [], []
        for t in keep:
            if t in nodes:
                a = np.asarray(ds["data"][nodes.index(t)])[: cfg["lockbox"]["per_link"]]
                if len(a):
                    xs.append(a.astype(np.float32)); ts.append(np.full(len(a), keep.index(t), np.int16)); ks.append(np.arange(len(a)))
        np.savez(part, X=np.concatenate(xs), tx=np.concatenate(ts), k=np.concatenate(ks), sha256=h)
        os.remove(out)
        log(f"lockbox: {f['date']} {f['rx']}: {sum(len(x) for x in xs)} packets kept (sha256 {h[:12]})")
    return parts


def assemble(cfg, manifest: dict, manytx_tx: list) -> Path:
    """Write the downloaded parts as one cache directory (data.write_cache) and its hardware measurements."""
    from .data import load_dataset, write_cache
    from .features import compute_hw_for_dataset

    lbdir = Path(cfg["paths"]["lockbox_dir"])
    keep = list(manytx_tx) + manifest["new_transmitters_all"]
    X, tx, rx, day, k = [], [], [], [], []
    for f in manifest["files"]:
        z = np.load(lbdir / "parts" / f"{f['date']}_{f['rx']}.npz")
        X.append(z["X"]); tx.append(z["tx"]); k.append(z["k"])
        rx.append(np.full(len(z["tx"]), manifest["receivers"].index(f["rx"])))
        day.append(np.full(len(z["tx"]), manifest["dates"].index(f["date"])))
    cdir = write_cache(lbdir / "cache", np.concatenate(X), np.concatenate(tx), np.concatenate(rx), np.concatenate(day), np.concatenate(k),
                       keep, manifest["receivers"], manifest["dates"], source="WiSig full release, locked test")
    ds = load_dataset(cdir, need_hw=False)
    np.save(cdir / "hw.npy", compute_hw_for_dataset(ds))
    return cdir
