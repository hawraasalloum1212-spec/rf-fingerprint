"""Lockbox step 1: read WiSig's index (packet COUNTS only, no signal) and write lockbox/manifest.json.

Safe to run at any time: it never opens a packet. It tells you how big the locked test is before you commit to it.
"""
from __future__ import annotations

from _common import dataset, setup
from rffa.io import save_json
from rffa.lockbox import MANIFEST, log_access, propose_manifest, read_index
from rffa.protocol import fold_devices


def main():
    args, cfg, log = setup(__doc__)
    ds = dataset(cfg, need_hw=False)
    idx = read_index(cfg)
    log(f"WiSig full release: {len(idx['tx'])} transmitters, {len(idx['rx'])} receivers, dates {idx['dates']}")
    unseen = {}
    for k in range(cfg["protocol"]["n_folds"]):
        cl, at, _ = fold_devices(ds, cfg, k)
        unseen[k] = ([ds.tx_names[i] for i in cl], [ds.tx_names[i] for i in at])
    schema = {"tx_names": ds.tx_names, "rx_names": ds.rx_names, "dates": ds.dates}
    man = propose_manifest(cfg, schema, idx, unseen)
    save_json(man, MANIFEST)
    log_access("MANIFEST", f"{len(man['receivers'])} receivers, {len(man['new_claimed'])}+{len(man['new_attackers'])} new transmitters, "
                           f"{man['total_GB']} GB ({man['locked_GB']} GB test day)")
    log(f"locked receivers ({len(man['receivers'])}): {man['receivers']}")
    log(f"new transmitters usable: {len(man['new_claimed'])} claimed + {len(man['new_attackers'])} attackers (of {len(man['new_transmitters_all'])} not in ManyTx)")
    log(f"download: {man['total_GB']} GB in {len(man['files'])} files, of which {man['locked_GB']} GB are the test day")
    for r, v in man["link_table"].items():
        log(f"  {r}: {v}")
    log(f"written {MANIFEST} - commit it. Nothing of the locked test has been read.")


if __name__ == "__main__":
    main()
