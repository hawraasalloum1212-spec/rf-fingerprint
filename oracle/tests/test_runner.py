"""Checks the runner itself on three tiny stages (no ORACLE data needed)."""
import json
from pathlib import Path

from oracle_auth import runner


def _write(tmp: Path, name: str, src: str) -> str:
    p = tmp / name
    p.write_text(src)
    return str(p)


def test_shared_namespace_order_and_logs(tmp_path):
    s1 = _write(tmp_path, "a.py", "x = 2\ndef f(v):\n    return v * x\n")
    s2 = _write(tmp_path, "b.py", "import pandas as pd\nT = pd.DataFrame({'gar': [f(3)]})\nT\n")
    s3 = _write(tmp_path, "c.py", "import matplotlib.pyplot as plt\nplt.plot([1, 2]); plt.show()\nassert T.gar[0] == 6\n")
    s4 = _write(tmp_path, "d.py", "raise RuntimeError('optional stage must not run')\n")
    sf = tmp_path / "stages.json"
    sf.write_text(json.dumps({"stages": [
        {"id": "a", "file": s1, "title": "a", "outputs": []},
        {"id": "b", "file": s2, "title": "b", "outputs": []},
        {"id": "c", "file": s3, "title": "c", "outputs": []},
        {"id": "d", "file": s4, "title": "d", "outputs": [], "enabled": False}]}))
    out = tmp_path / "res"
    assert runner.run(stages_file=sf, out_dir=out) == 0
    assert "gar" in (out / "logs" / "002_b.log").read_text()          # last expression displayed, like a notebook
    assert (out / "figures" / "003_c_01.png").exists()                 # figures saved instead of shown
    assert "c,ok" in (out / "logs" / "run_summary.csv").read_text()


def test_until_and_failure(tmp_path):
    s1 = _write(tmp_path, "a.py", "raise ValueError('boom')\n")
    s2 = _write(tmp_path, "b.py", "y = 1\n")
    sf = tmp_path / "stages.json"
    sf.write_text(json.dumps({"stages": [{"id": "a", "file": s1, "title": "a", "outputs": []},
                                         {"id": "b", "file": s2, "title": "b", "outputs": []}]}))
    assert runner.run(stages_file=sf, out_dir=tmp_path / "r") == 1
    assert "boom" in (tmp_path / "r" / "logs" / "001_a.log").read_text()


def test_real_stage_files_parse():
    import ast
    stages = runner.load_stages()
    assert len(stages) > 70
    for s in stages:
        ast.parse((runner.ROOT / s.file).read_text())



def test_only_runs_setup_requirements_and_requested(tmp_path):
    """--only b,c runs the setup stage, b's requirement h, then b and c, in run order; a is left out"""
    (tmp_path / "00_setup").mkdir()
    (tmp_path / "00_setup" / "s1.py").write_text("order = ['s1']\n")
    for n in ["a", "h", "b"]:
        (tmp_path / f"{n}.py").write_text(f"order = order + ['{n}']\n")
    (tmp_path / "c.py").write_text("order = order + ['c']\nassert order == ['s1', 'h', 'b', 'c'], order\n")
    st = [{"id": "s1", "file": str(tmp_path / "00_setup" / "s1.py"), "title": "s1", "outputs": []}]
    st += [{"id": n, "file": str(tmp_path / f"{n}.py"), "title": n, "outputs": []} for n in ["a", "h", "b", "c"]]
    st[3]["requires"] = ["h"]
    sf = tmp_path / "stages.json"
    sf.write_text(json.dumps({"stages": st}))
    assert runner.run(stages_file=sf, out_dir=tmp_path / "r", only=["b", "c"]) == 0
