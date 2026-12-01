"""Run every step end to end on the small synthetic dataset (GPU if visible, else CPU). Checks the code, not the science.

    python scripts/smoke_test.py            # about 5 to 10 minutes on a GPU
The outputs go to runs/smoke/ (ignored by git). Exits non-zero at the first failing step.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CFG = str(ROOT / "configs" / "smoke.yaml")


def fake_brisc(path: Path, n_conf=80, n_sub=242, seed=0):
    rng = np.random.default_rng(seed)
    k = np.arange(n_sub)
    H = np.stack([(1 + 0.3 * rng.standard_normal()) * np.exp(1j * (0.02 * rng.standard_normal() * k)) * (1 + 0.2 * np.cos(k / rng.uniform(5, 40)))
                  for _ in range(n_conf)])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, H_k=H.astype(np.complex64), H_ref=np.ones(n_sub, np.complex64))


def step(name, args):
    t0 = time.time()
    print(f"\n===== {name} =====", flush=True)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / name), "--config", CFG] + args, cwd=ROOT)
    if r.returncode:
        sys.exit(f"smoke test FAILED at {name}")
    print(f"----- {name} ok ({time.time() - t0:.0f} s)")


def main():
    import torch

    print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    out = ROOT / "runs" / "smoke"
    if "--fresh" in sys.argv and out.exists():
        shutil.rmtree(out)
    brisc = out / "brisc.npz"
    fake_brisc(brisc)
    plan = [("prepare_data.py", ["--synthetic"]), ("run_cv.py", []), ("run_attack.py", []),
            ("run_ris.py", ["--set", f"paths.brisc_means={brisc.as_posix()}", "--folds", "0"]),
            ("run_edge.py", ["--folds", "0"]), ("run_explain.py", ["--folds", "0"]),
            ("run_train_ablation.py", ["--folds", "0"]), ("report.py", ["--dest", str(out / "report")])]
    # --from=run_edge.py resumes at that step (finished steps also skip their own finished folds)
    start = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--from=")), plan[0][0])
    names = [n for n, _ in plan]
    for name, extra in plan[names.index(start):]:
        step(name, extra)
    print("\nSMOKE TEST PASSED - tables in", out / "report" / "tables.md")


if __name__ == "__main__":
    main()
