"""Reproduction check: every recomputed table against the one in the report

Stage verify of the ORACLE authentication pipeline (stage 80 of 82 in run order).
Source: notebook cell(s) X2. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== X2. REPRODUCTION CHECK (LAST cell): every recomputed table against the one in the paper =====================
# Compares each result table written by this run with the copy saved when the paper's numbers were produced (bundle/expected).
# A table MATCHES when every number agrees within 0.05 (percentage points) + 0.1 % of its size, and the missing values are the same.
import os, glob, numpy as np, pandas as pd
_x_exp = os.environ.get("ORACLE_EXPECTED", "results/paper")
_x_rows = []
for _x_f in sorted(glob.glob(os.path.join(_x_exp, "*.csv"))):
    _x_n = os.path.basename(_x_f); _x_g = os.path.join(WORK, _x_n)
    if not os.path.exists(_x_g):
        _x_rows.append(dict(table=_x_n, status="not rerun in this session")); continue
    a, b = pd.read_csv(_x_f), pd.read_csv(_x_g)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        _x_rows.append(dict(table=_x_n, status=f"DIFFERENT SHAPE {a.shape} vs {b.shape}")); continue
    num = a.select_dtypes("number").columns
    A, B = a[num].to_numpy(float), b[num].to_numpy(float)
    same_nan = bool((np.isnan(A) == np.isnan(B)).all())
    d = np.abs(A - B); ok = np.isnan(d) | (d <= 0.05 + 1e-3 * np.abs(A))
    txt = (a.drop(columns=num).astype(str).values == b.drop(columns=num).astype(str).values).all()
    _x_rows.append(dict(table=_x_n, status="MATCH" if (ok.all() and same_nan and txt) else "DIFFERS",
                        largest_difference=float(np.nanmax(d)) if d.size and not np.isnan(d).all() else 0.0, numbers=int(np.isfinite(A).sum())))
_x_R = pd.DataFrame(_x_rows); display(_x_R)
print(_x_R.status.value_counts().to_string())
_x_R.to_csv(os.path.join(WORK, "X2_reproduction_check.csv"), index=False)
