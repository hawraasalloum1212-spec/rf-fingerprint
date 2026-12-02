"""Configuration: paths, distance split, constants, list of recordings (raw or replay)

Stage config of the ORACLE authentication pipeline (stage 1 of 82 in run order).
Source: notebook cell(s) 1. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# Configuration, data location and the recording list.
# Paths come from environment variables (see README); the defaults are the Google Drive paths the study used.
# If data/bundle/cache exists (or $ORACLE_BUNDLE), the pipeline runs in REPLAY mode from the saved per-frame traits:
# no raw recordings are read, and every constant, split and seed is identical.
import os, re, glob, sys, time, json, numpy as np, pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)

N_READ = 8_000_000                 # samples read per recording (of 20 M)
FS = 5e6
D_GAL, D_VAL, D_TEST = [2, 14, 26, 50, 62], [38], [8, 20, 32, 44, 56]
NS = [1, 4, 16, 64, 128, 256]      # frames per decision (256 frames = 0.5 s of signal)
K1 = 30                            # OFDM symbols per frame for the v1 features
K_MAX = 100                        # OFDM symbols per frame for the v2 features

REPRO = os.environ.get("ORACLE_BUNDLE") or next((p for p in ["data/bundle", "/content/ORACLE_repro_bundle"]
                                                 if os.path.isdir(os.path.join(p, "cache"))), "data/bundle")
REPLAY = os.path.isdir(os.path.join(REPRO, "cache"))
if not REPLAY:
    if os.environ.get("ORACLE_RAW"):
        cands = [os.environ["ORACLE_RAW"]]
    else:
        if "google.colab" in sys.modules and not os.path.isdir("/content/drive/MyDrive"):
            from google.colab import drive; drive.mount("/content/drive")
        cands = [d for p in ["/content/drive/MyDrive/KRI-16Devices-RawData", "/content/drive/MyDrive/*/KRI-16Devices-RawData",
                             "/content/drive/.shortcut-targets-by-id/*/KRI-16Devices-RawData"] for d in glob.glob(p)]
    cands = [d for d in cands if glob.glob(os.path.join(d, "*ft", "*.sigmf-data"))]
    assert cands, "No raw ORACLE data (set ORACLE_RAW) and no bundle at " + REPRO + " (see README, Quick start)"
    ROOT = cands[0]
    WORK = os.environ.get("ORACLE_WORK", "/content/drive/MyDrive/ORACLE_Final")
    V2_WORK = os.environ.get("ORACLE_V2_WORK", "/content/drive/MyDrive/ORACLE_ChannelRemoval_v2"); os.makedirs(WORK, exist_ok=True)
    pat = re.compile(r"WiFi_air_X310_([0-9A-Fa-f]+)_(\d+)ft_run(\d+)\.sigmf-data$")
    rows = [dict(path=f, serial=m.group(1).upper(), dist=int(m.group(2)), run=int(m.group(3)))
            for f in glob.glob(os.path.join(ROOT, "*ft", "*.sigmf-data")) for m in [pat.search(os.path.basename(f))] if m]
    man = pd.DataFrame(rows).sort_values(["dist", "run", "serial"]).reset_index(drop=True)
else:
    import shutil
    ROOT = "REPLAY (saved per-frame traits in " + REPRO + ", no raw recordings)"
    WORK = os.environ.get("ORACLE_WORK", "results/run"); V2_WORK = WORK; os.makedirs(WORK, exist_ok=True)
    for _f in glob.glob(os.path.join(REPRO, "cache", "*.npz")):         # fresh copy: the bundle itself is never modified
        if not os.path.exists(os.path.join(WORK, os.path.basename(_f))): shutil.copy2(_f, WORK)
    man = pd.read_csv(os.path.join(REPRO, "manifest.csv"), dtype={"serial": str}); man["path"] = None
    man = man.sort_values(["dist", "run", "serial"]).reset_index(drop=True)
SER = sorted(man.serial.unique()); S2I = {s: i for i, s in enumerate(SER)}; DIST = sorted(man.dist.unique())
assert not (set(D_GAL) | set(D_VAL)) & set(D_TEST)
def read(path):
    if path is None: raise RuntimeError("REPLAY mode: this step needs the raw recordings, and its cache is missing from the bundle")
    return np.asarray(np.memmap(path, dtype=np.complex128, mode="r")[:N_READ]).astype(np.complex64)
print(ROOT, "|", len(man), "recordings |", len(SER), "radios | outputs in", WORK)
