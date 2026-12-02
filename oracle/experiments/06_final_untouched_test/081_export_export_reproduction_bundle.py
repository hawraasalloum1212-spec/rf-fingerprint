"""Export the reproduction bundle (per-frame traits, manifest, reference tables, versions)

Stage export of the ORACLE authentication pipeline (stage 81 of 82 in run order).
Source: notebook cell(s) X1. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== X1. EXPORT THE REPRODUCTION BUNDLE (run ONCE in YOUR Colab, at the END of the notebook) =====================
# Copies everything a grader needs to rerun the notebook WITHOUT the 10 GB of raw ORACLE recordings:
#   cache/     every saved feature / augmentation file of WORK (*.npz): per-frame traits of all 352 recordings,
#              the untouched samples 8M-20M (Z1), the C1/C2/P7/E24 degraded copies
#   expected/  every result table the notebook produced (*.csv): the numbers the rerun must give again
#   manifest.csv (radio, distance, run of each recording), diag.csv (the frame check of section 1), environment.json
# Then it zips cache/ (one file to upload as a GitHub Release asset) and prints the sizes.
import os, glob, shutil, json, sys, hashlib
import numpy, pandas, sklearn, scipy
_X_B = os.environ.get("ORACLE_EXPORT", "/content/drive/MyDrive/ORACLE_repro_bundle")
for _x_d in ("cache", "expected"): os.makedirs(os.path.join(_X_B, _x_d), exist_ok=True)
man.drop(columns="path").to_csv(os.path.join(_X_B, "manifest.csv"), index=False)
DIAG.to_csv(os.path.join(_X_B, "diag.csv"), index=False)
for _x_f in sorted(glob.glob(os.path.join(WORK, "*.npz"))): shutil.copy2(_x_f, os.path.join(_X_B, "cache"))
for _x_f in sorted(glob.glob(os.path.join(WORK, "*.csv"))): shutil.copy2(_x_f, os.path.join(_X_B, "expected"))
_x_env = dict(python=sys.version.split()[0], numpy=numpy.__version__, pandas=pandas.__version__,
              scikit_learn=sklearn.__version__, scipy=scipy.__version__, N_READ=N_READ, K_MAX=K_MAX, P0=int(P0))
json.dump(_x_env, open(os.path.join(_X_B, "environment.json"), "w"), indent=1)
open(os.path.join(_X_B, "requirements.txt"), "w").write(
    f"numpy=={numpy.__version__}\npandas=={pandas.__version__}\nscikit-learn=={sklearn.__version__}\nscipy=={scipy.__version__}\nmatplotlib\ntqdm\n")
_x_sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
_x_rows = [(os.path.relpath(f, _X_B), os.path.getsize(f) / 1e6, _x_sha(f)) for f in sorted(glob.glob(os.path.join(_X_B, "**", "*.*"), recursive=True))]
pandas.DataFrame(_x_rows, columns=["file", "MB", "sha256_16"]).to_csv(os.path.join(_X_B, "checksums.csv"), index=False)
_x_zip = shutil.make_archive("/content/oracle_cache", "zip", _X_B, "cache")
shutil.copy2(_x_zip, os.path.join(_X_B, "oracle_cache.zip"))
_x_mb = lambda d: sum(s for f, s, _ in _x_rows if f.startswith(d))
print(f"cache/    {_x_mb('cache'):8.1f} MB  ({sum(f.startswith('cache') for f, _, _ in _x_rows)} files)")
print(f"expected/ {_x_mb('expected'):8.1f} MB  ({sum(f.startswith('expected') for f, _, _ in _x_rows)} tables)")
print(f"oracle_cache.zip {os.path.getsize(_x_zip) / 1e6:8.1f} MB  -> upload as a GitHub Release asset (limit 2000 MB per file)")
print("environment:", _x_env)
print("bundle folder on Drive:", _X_B)


