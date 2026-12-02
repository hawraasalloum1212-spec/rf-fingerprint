# Builds the replay bundle from the files the study ALREADY saved on Google Drive.
# Paste into a NEW, empty Colab notebook and run. Nothing is recomputed: it only lists file names and copies files (minutes).
# Output: MyDrive/ORACLE_repro_bundle/ with cache/ (saved traits), expected/ (result tables), manifest.csv, diag.csv,
#         environment.json, checksums.csv, and oracle_cache.zip (for the GitHub release).
from google.colab import drive
drive.mount("/content/drive")
import os, re, glob, shutil, json, sys, hashlib, io
import numpy, pandas as pd, sklearn, scipy

WORK = "/content/drive/MyDrive/ORACLE_Final"                     # where the notebook saved its caches and tables
OUT = "/content/drive/MyDrive/ORACLE_repro_bundle"
raw = [d for p in ["/content/drive/MyDrive/KRI-16Devices-RawData", "/content/drive/MyDrive/*/KRI-16Devices-RawData",
                   "/content/drive/.shortcut-targets-by-id/*/KRI-16Devices-RawData"] for d in glob.glob(p)]
assert raw and os.path.isdir(WORK), "raw-data folder or ORACLE_Final not found on Drive"
for d in ("cache", "expected"): os.makedirs(os.path.join(OUT, d), exist_ok=True)

# 1. the list of recordings, from the FILE NAMES only (no recording is opened)
pat = re.compile(r"WiFi_air_X310_([0-9A-Fa-f]+)_(\d+)ft_run(\d+)\.sigmf-data$")
man = pd.DataFrame([dict(serial=m.group(1).upper(), dist=int(m.group(2)), run=int(m.group(3)))
                    for f in glob.glob(os.path.join(raw[0], "*ft", "*.sigmf-data")) for m in [pat.search(os.path.basename(f))] if m])
man = man.sort_values(["dist", "run", "serial"]).reset_index(drop=True)
man.to_csv(os.path.join(OUT, "manifest.csv"), index=False)
print("recordings:", len(man), "| radios:", man.serial.nunique())

# 2. the frame check of section 1 (as printed by the notebook on the raw data)
pd.read_csv(io.StringIO("""recording,frames_found,good_ltf,median_LTF_match,median_frame_spacing,autocorr_lag16,autocorr_lag32,autocorr_lag64,autocorr_lag80
3123D54_2ft_run1,833,833,0.927315,9600.0,0.018,0.014,0.207,0.008
3123D54_8ft_run1,832,832,0.926678,9600.0,0.017,0.014,0.206,0.008
3123D54_14ft_run1,832,832,0.926544,9600.0,0.018,0.011,0.206,0.008
3123D54_20ft_run1,833,833,0.927173,9600.0,0.016,0.014,0.207,0.008
3123D54_26ft_run1,833,833,0.925289,9600.0,0.016,0.013,0.206,0.008
3123D54_32ft_run1,832,832,0.924571,9600.0,0.018,0.011,0.203,0.008
3123D54_38ft_run1,832,832,0.901180,9600.0,0.016,0.020,0.201,0.006
3123D54_44ft_run1,832,832,0.911621,9600.0,0.016,0.014,0.202,0.007
3123D54_50ft_run1,832,832,0.915146,9600.0,0.017,0.015,0.199,0.008
3123D54_56ft_run1,832,832,0.854167,9600.0,0.021,0.014,0.195,0.007
3123D54_62ft_run1,0,0,,,0.010,0.025,0.121,0.017""")).to_csv(os.path.join(OUT, "diag.csv"), index=False)

# 3. the saved caches and the result tables
for f in sorted(glob.glob(os.path.join(WORK, "*.npz"))):
    dst = os.path.join(OUT, "cache", os.path.basename(f))
    if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(f): shutil.copy2(f, dst)
for f in sorted(glob.glob(os.path.join(WORK, "*.csv"))): shutil.copy2(f, os.path.join(OUT, "expected"))
assert glob.glob(os.path.join(OUT, "cache", "frame_features_final_*.npz")), "the per-frame trait cache is missing in ORACLE_Final"

# 4. versions, checksums, zip
env = dict(python=sys.version.split()[0], numpy=numpy.__version__, pandas=pd.__version__, scikit_learn=sklearn.__version__, scipy=scipy.__version__)
json.dump(env, open(os.path.join(OUT, "environment.json"), "w"), indent=1)
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
rows = [(os.path.relpath(f, OUT), round(os.path.getsize(f) / 1e6, 2), sha(f)) for f in sorted(glob.glob(os.path.join(OUT, "**", "*.*"), recursive=True))
        if not f.endswith(".zip")]
pd.DataFrame(rows, columns=["file", "MB", "sha256_16"]).to_csv(os.path.join(OUT, "checksums.csv"), index=False)
z = shutil.make_archive("/content/oracle_cache", "zip", OUT, "cache"); shutil.copy2(z, os.path.join(OUT, "oracle_cache.zip"))
print(f"cache: {sum(s for f, s, _ in rows if f.startswith('cache')):.0f} MB in {sum(f.startswith('cache') for f, _, _ in rows)} files"
      f" | tables: {sum(f.startswith('expected') for f, _, _ in rows)} | zip: {os.path.getsize(z) / 1e6:.0f} MB")
print("done ->", OUT)
