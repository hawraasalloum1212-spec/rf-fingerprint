"""Runs the experiment stages in their fixed order inside one shared namespace.

The study was developed as a sequence of steps where each step uses what the earlier ones built
(the receiver, the per-frame traits, the fitted models, the thresholds). The runner keeps exactly that
behaviour: every stage file in experiments/ is executed, in the order of experiments/stages.json, in the
same namespace. Each stage's printed output goes to results/logs/, its figures to results/figures/,
and its tables are written by the stage itself to the work folder (results/run/ in replay mode).
"""
from __future__ import annotations

import ast
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Stage:
    id: str
    file: str
    title: str
    outputs: list
    enabled: bool = True
    notebook_cells: list | None = None
    requires: list | None = None


def load_stages(stages_file: Path | None = None) -> list[Stage]:
    stages_file = Path(stages_file or ROOT / "experiments" / "stages.json")
    data = json.loads(stages_file.read_text())
    return [Stage(**s) for s in data["stages"]]


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def _display(obj=None, *args, **kwargs):
    """Plain-text stand-in for the notebook's display()."""
    try:
        import pandas as pd
        if isinstance(obj, (pd.DataFrame, pd.Series)):
            print(obj.to_string())
            return
        if hasattr(obj, "data") and hasattr(obj, "to_string"):      # pandas Styler
            print(obj.data.to_string())
            return
    except ImportError:
        pass
    print(obj)


def _compile_stage(path: Path):
    """Compile a stage; like a notebook cell, a final bare expression is displayed."""
    tree = ast.parse(path.read_text(), filename=str(path))
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body[-1]
        call = ast.Expr(ast.Call(func=ast.Name("__show_last__", ast.Load()), args=[last.value], keywords=[]))
        tree.body[-1] = ast.copy_location(call, last)
        ast.fix_missing_locations(tree)
    return compile(tree, str(path), "exec")


def _install_figure_saver(fig_dir: Path, state: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def show(*args, **kwargs):
        for num in plt.get_fignums():
            state["n"] += 1
            plt.figure(num).savefig(fig_dir / f"{state['stage']}_{state['n']:02d}.png", dpi=150, bbox_inches="tight")
        plt.close("all")

    plt.show = show
    return plt


def run(until: str | None = None, skip: list[str] | None = None, only_disabled: list[str] | None = None,
        only: list[str] | None = None, keep_going: bool = False, stages_file: Path | None = None, out_dir: Path | None = None) -> int:
    os.chdir(ROOT)
    out_dir = Path(out_dir or ROOT / "results")
    log_dir, fig_dir = out_dir / "logs", out_dir / "figures"
    log_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    stages = load_stages(stages_file)
    ids = [s.id for s in stages]
    if until and until not in ids:
        raise SystemExit(f"unknown stage {until!r}; see: python -m oracle_auth list")
    skip = set(skip or [])
    extra = set(only_disabled or [])
    if only:                                   # the setup stages + the requested stages + what they require, in run order
        unknown = [i for i in only if i not in ids]
        if unknown:
            raise SystemExit(f"unknown stage(s) {unknown}; see: python -m oracle_auth list")
        want = set(only)
        for s_ in stages:
            if s_.id in want:
                want |= set(s_.requires or [])
        setup = {s_.id for s_ in stages if "/00_setup/" in s_.file}
        keep = want | setup
        skip |= {s_.id for s_ in stages if s_.id not in keep}
        extra |= want

    state = {"stage": "", "n": 0}
    plt = _install_figure_saver(fig_dir, state)
    ns = {"__name__": "__oracle_pipeline__", "display": _display,
          "__show_last__": lambda v: None if v is None else _display(v)}
    summary, status = [], 0
    for i, st in enumerate(stages, 1):
        if not st.enabled and st.id not in extra:
            continue
        if st.id in skip:
            if not only:
                summary.append((i, st.id, "skipped", 0.0))
            continue
        state.update(stage=f"{i:03d}_{st.id}", n=0)
        log_path = log_dir / f"{i:03d}_{st.id}.log"
        t0 = time.time()
        print(f"\n[{i:03d}] {st.id}: {st.title}", flush=True)
        with open(log_path, "w") as log:
            old = sys.stdout
            sys.stdout = _Tee(old, log)
            try:
                exec(_compile_stage(ROOT / st.file), ns)
                plt.show()
                result = "ok"
            except Exception:
                traceback.print_exc(file=sys.stdout)
                result = "FAILED"
            finally:
                sys.stdout = old
        dt = time.time() - t0
        summary.append((i, st.id, result, round(dt, 1)))
        print(f"[{i:03d}] {st.id}: {result} in {dt / 60:.1f} min (log: {log_path.relative_to(ROOT) if log_path.is_relative_to(ROOT) else log_path})", flush=True)
        if result == "FAILED":
            status = 1
            if not keep_going:
                break
        if until and st.id == until:
            break
    with open(log_dir / "run_summary.csv", "w") as f:
        f.write("order,stage,status,seconds\n")
        f.writelines(f"{a},{b},{c},{d}\n" for a, b, c, d in summary)
    print(f"\nsummary: {log_dir / 'run_summary.csv'}")
    return status
