"""Download BRISC (measured RIS channels, Zenodo 10.5281/zenodo.18714621, CC BY 4.0) and keep only what S2 needs.

BRISC: 5.53 GHz Wi-Fi CSI (242 subcarriers) measured through a 256-element 1-bit RIS, about 10,000 RIS configurations,
9 transmitter positions, fixed receiver. Each position file is 2.2 GB; this script downloads one position at a time,
keeps N_CONF configurations common to every position, and writes a small file (a few tens of MB):
    ref[pos, conf, subcarrier]          enrolled channel = mean of the FIRST half of that configuration's frames
    att[pos, conf, frame, subcarrier]   up to N_ATT individual frames from the SECOND half (later in time: the attempts)
Run in Colab (it needs internet and about 3 GB of free disk at a time):  python brisc/brisc_prepare.py --out /content/drive/MyDrive/brisc_s2.npz
"""
import argparse, os, sys, urllib.request, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--positions", default="1,2,3,4,5,6,7,8,9")
ap.add_argument("--antenna", default="Log", choices=["Log", "Dipole"])
ap.add_argument("--n-conf", type=int, default=256); ap.add_argument("--n-att", type=int, default=8)
ap.add_argument("--rx", type=int, default=0, help="receiver antenna to keep (the receiver has two)")
ap.add_argument("--tmp", default="/content/brisc_tmp"); ap.add_argument("--out", default="/content/drive/MyDrive/brisc_s2.npz")
ap.add_argument("--local", default=None, help="folder that already holds the .mat files (skip the download)")
a = ap.parse_args()
URL = "https://zenodo.org/records/18714621/files/{}?download=1"
os.makedirs(a.tmp, exist_ok=True)

def load_mat(path):
    """BRISC .mat -> (csi[frames, subcarriers, rx...] complex, confId[frames]); handles both MATLAB formats"""
    try:
        import scipy.io as sio
        m = sio.loadmat(path, variable_names=["csi", "confId"]); csi, cid = np.asarray(m["csi"]), np.asarray(m["confId"]).ravel()
    except NotImplementedError:                                   # MATLAB v7.3 = HDF5
        import h5py
        with h5py.File(path, "r") as f:
            c = f["csi"][()]
            csi = c["real"] + 1j * c["imag"] if c.dtype.names else c
            csi = np.transpose(csi)                               # h5py reads MATLAB arrays transposed
            cid = np.asarray(f["confId"][()]).ravel()
    n = len(cid)
    ax = [i for i, s in enumerate(csi.shape) if s == n]           # put the frame axis first
    if not ax: raise ValueError(f"csi shape {csi.shape} has no axis of length {n} (frames)")
    csi = np.moveaxis(csi, ax[0], 0)
    sc = [i for i, s in enumerate(csi.shape) if s == 242 and i != 0]
    csi = np.moveaxis(csi, sc[0], 1) if sc else csi               # subcarriers second
    if csi.ndim == 3: csi = csi[:, :, a.rx if csi.shape[2] > a.rx else 0]
    return csi.reshape(n, -1).astype(np.complex64), cid.astype(np.int64)

positions = [int(p) for p in a.positions.split(",")]; per = {}
for p in positions:                                               # shrink each position right away (Colab RAM is ~12 GB)
    name = f"antenna{a.antenna}_pos{p}.mat"; path = os.path.join(a.local or a.tmp, name)
    if not os.path.exists(path):
        print(f"downloading {name} (2.2 GB) ...", flush=True); urllib.request.urlretrieve(URL.format(name), path)
    csi, cid = load_mat(path); u = np.unique(cid)
    print(f"pos{p}: {csi.shape[0]} frames, {csi.shape[1]} subcarriers, {len(u)} configurations", flush=True)
    order = np.argsort(cid, kind="stable"); starts = np.searchsorted(cid[order], u)
    m = np.zeros((len(u), csi.shape[1]), np.complex64); f = np.full((len(u), a.n_att, csi.shape[1]), np.nan + 0j, np.complex64)
    for j, (s0, s1) in enumerate(zip(starts, list(starts[1:]) + [len(cid)])):
        fr = csi[order[s0:s1]]; h = max(1, len(fr) // 2)           # frames stay in time order inside each configuration
        m[j] = fr[:h].mean(0); later = fr[h:][: a.n_att]; f[j, : len(later)] = later
    per[p] = (u, m, f); del csi, cid
    if not a.local: os.remove(path)                               # free the disk before the next position
common = sorted(set.intersection(*[set(u) for u, _, _ in per.values()]))
rng = np.random.default_rng(0); confs = np.sort(rng.choice(common, min(a.n_conf, len(common)), replace=False))
ref = np.stack([per[p][1][np.searchsorted(per[p][0], confs)] for p in positions])
att = np.stack([per[p][2][np.searchsorted(per[p][0], confs)] for p in positions])
keep = np.abs(ref).mean((0, 1)) > 1e-6 * np.abs(ref).mean()       # drop empty (null / guard) subcarriers
np.savez_compressed(a.out, ref=ref[..., keep], att=att[..., keep], confs=confs, positions=np.array(positions), antenna=a.antenna)
print(f"saved {a.out}: {len(positions)} positions x {len(confs)} configurations x {int(keep.sum())} subcarriers, "
      f"{a.n_att} later frames each ({os.path.getsize(a.out) / 1e6:.1f} MB)")
