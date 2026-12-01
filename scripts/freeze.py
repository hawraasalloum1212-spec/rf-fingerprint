"""Lockbox step 2: freeze the code before the locked test is opened.

Refuses unless the selection has been made (results/selection.json), the manifest exists, and PREREGISTRATION.md has no
open "TO FILL" markers. Writes lockbox/FROZEN.json (hashes of src/, configs/, scripts/, PREREGISTRATION.md).
Then commit and tag:   git add -A && git commit -m "Freeze before the locked test" && git tag lockbox-freeze
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rffa.lockbox import MANIFEST, freeze  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    sel = ROOT / "results" / "selection.json"
    assert sel.exists(), "results/selection.json missing: run scripts/report.py after the cross-validation and the attack"
    assert MANIFEST.exists(), "lockbox/manifest.json missing: run scripts/lockbox_index.py"
    pre = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    assert "TO FILL" not in pre, "PREREGISTRATION.md still has 'TO FILL' markers: complete section 6 first"
    s = json.load(open(sel))
    rec = freeze(a.note or f"selected system: {s.get('selected') or s.get('fallback')}")
    print(f"frozen {len(rec['files'])} files at {rec['frozen_at']} (git {rec['git_commit']}). Commit and tag it now.")


if __name__ == "__main__":
    main()
