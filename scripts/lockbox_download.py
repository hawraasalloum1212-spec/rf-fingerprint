"""Lockbox step 3: download the locked receivers' files (refused before the freeze) and build their cache.

Downloads the reference and enrollment days first, then the test day, keeps `per_link` packets per link, deletes each
raw file after extraction and records its sha256. Resumable: finished files are skipped.
"""
from __future__ import annotations

import json

from _common import dataset, setup
from rffa.lockbox import MANIFEST, assemble, download, verify_freeze


def main():
    args, cfg, log = setup(__doc__)
    verify_freeze()
    man = json.load(open(MANIFEST))
    ds = dataset(cfg, need_hw=False)
    download(cfg, man, ds.tx_names, locked=False, log=log)
    download(cfg, man, ds.tx_names, locked=True, log=log)
    cdir = assemble(cfg, man, ds.tx_names)
    log(f"locked-test cache ready: {cdir}")


if __name__ == "__main__":
    main()
