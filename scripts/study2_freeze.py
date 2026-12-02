"""Second study, step 2: freeze the code, the configuration, PREREGISTRATION_v2.md and the development choice.

Refuses unless: the development choice exists (results/study2/dev/choice.json), configs/study2.yaml carries the same
weight, and PREREGISTRATION_v2.md has no "TO FILL" marker. Writes lockbox/study2/FROZEN.json and logs the freeze in
lockbox/study2/ACCESS_LOG.md. Then commit and tag:
    git add -A && git commit -m "Freeze study 2" && git tag study2-freeze && git push --tags
Run on your computer (no data or GPU needed).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rffa.config import load_config  # noqa: E402
from rffa.lockbox import freeze  # noqa: E402

CHOICE = "results/study2/dev/choice.json"
PREREG = "PREREGISTRATION_v2.md"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    assert (ROOT / CHOICE).exists(), f"{CHOICE} missing: run scripts/study2_develop.py on all folds first"
    cfg = load_config(ROOT / "configs" / "study2.yaml")
    chosen = json.load(open(ROOT / CHOICE, encoding="utf-8"))["chosen_alpha"]
    alpha = cfg["study2"]["alpha"]
    assert alpha is not None, "set study2.alpha in configs/study2.yaml from the development choice"
    assert str(alpha) == str(chosen) or (alpha != "none" and chosen != "none" and float(alpha) == float(chosen)), \
        f"configs/study2.yaml has alpha {alpha}, the development chose {chosen}"
    assert "TO FILL" not in (ROOT / PREREG).read_text(encoding="utf-8"), f"{PREREG} still has 'TO FILL' markers"
    rec = freeze(a.note or f"study 2, adaptation weight {alpha}", study="study2", extra=[PREREG, CHOICE])
    print(f"frozen {len(rec['files'])} files at {rec['frozen_at']} (git {rec['git_commit']}). Commit, tag study2-freeze, push.")


if __name__ == "__main__":
    main()
