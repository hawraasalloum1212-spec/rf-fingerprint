"""Inspection: the 8 recordings that drift most along the distance direction (printout)

Stage D3c of the ORACLE authentication pipeline (stage 79 of 82 in run order).
Source: notebook cell(s) 111. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
out = sorted(((abs((Zk[k] - rmean[k[0]]) @ ddir), k) for k in ks), reverse=True)[:8]
for v, k in out: print(k, "drift =", round(v, 2), "| in gallery" if k[1] in D_GAL else "")
