"""Helper: swap test recordings for their never-seen part (used by E11)

Stage untouched of the ORACLE authentication pipeline (stage 60 of 82 in run order).
Source: notebook cell(s) 89. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# helper for E11: swap the test recordings for their never-seen part (same as in Z2)
from contextlib import contextmanager
EMPTY = {f: np.zeros((0,) + FF[next(iter(KEYS))][f].shape[1:], np.float32) for f in FF[next(iter(KEYS))]}
@contextmanager
def untouched(dists):
    ks = [k for k in KEYS if k[1] in dists]; saved = {k: (FF[k], INFO[k]) for k in ks}
    try:
        for k in ks:
            ok_ = FF_B.get(k) is not None and len(FF_B[k]["cf2"]) >= 16
            FF[k] = FF_B[k] if ok_ else EMPTY; INFO[k] = {**INFO[k], "snr_db": INFO_B[k]["snr_db"] if ok_ else np.nan}
        yield
    finally:
        for k, (f, i) in saved.items(): FF[k] = f; INFO[k] = i
print("untouched() ready | untouched recordings loaded:", len(FF_B))
