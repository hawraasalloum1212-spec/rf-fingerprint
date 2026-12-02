"""P5. PAPER 2 (triplet + domain-adversarial) and the UNSUPERVISED CONTRASTIVE paper

Stage P5 of the ORACLE authentication pipeline (stage 24 of 82 in run order).
Source: notebook cell(s) 34. Run through the pipeline (python -m oracle_auth run), not on its own:
stages share one namespace, exactly like notebook cells.
"""
# ===================== P5. PAPER 2 (triplet + domain-adversarial) and the UNSUPERVISED CONTRASTIVE paper =====================
# Small network on the traits (d -> 64 -> 64 -> 16), trained ONLY on the gallery recordings (2-62 ft; 2-50 ft for S3b):
#   P5a triplet, batch-hard: anchor/positive = same radio at DIFFERENT distances, negative = closest other radio, margin 0.3
#   P5b P5a + domain-adversarial head (gradient reversal) that tries to predict the distance from the embedding (DANN schedule, max 0.1)
#   P5c unsupervised contrastive (SimCLR / NT-Xent, no radio labels): two random packet windows of the SAME recording are a
#       positive pair, every other recording in the batch is a negative.
# Checkpoint every 150 steps on 38 ft validation AUC (LDA on the embedding). The embedding then replaces the traits and the
# SAME LDA / thresholds / test decisions are used. 3 seeds each. ~25-35 min on CPU in total.
import torch, torch.nn as nn, torch.nn.functional as F
class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None
class EmbNet(nn.Module):
    def __init__(s, d_in, n_dom):
        super().__init__(); s.f = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 16))
        s.dom = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, n_dom))
    def forward(s, x, lam=0.0): z = s.f(x); return z, s.dom(GradRev.apply(z, lam))
def batch_hard(z, y, d, m=0.3):
    z = F.normalize(z, dim=1); D = torch.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1) + 1e-12); same = y[:, None] == y[None]; pos = same & (d[:, None] != d[None]); neg = ~same
    dp = (D * pos).max(1).values; dn = D.masked_fill(~neg, 1e9).min(1).values; ok = pos.any(1)
    return F.relu(dp - dn + m)[ok].mean()
def nt_xent(z1, z2, T=0.1):
    z = F.normalize(torch.cat([z1, z2]), dim=1); s = z @ z.T / T; n_ = len(z1)
    s = s.masked_fill(torch.eye(2 * n_, dtype=torch.bool), -1e9); tgt = torch.cat([torch.arange(n_, 2 * n_), torch.arange(0, n_)])
    return F.cross_entropy(s, tgt)
def train_embedding(gal, rep, seed, mode, steps=1500):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); n_eval = cfg("S3")[2]
    pool = {(S2I[s], j): [arr(k, rep) for k in keys([d]) if k[0] == s] for s in SER for j, d in enumerate(gal)}
    pool = {k: [a for a in v if len(a) >= 32] for k, v in pool.items()}; pool = {k: v for k, v in pool.items() if v}
    recs = [arr(k, rep) for k in keys(gal)]; recs = [a for a in recs if len(a) >= 64]
    Xtr, _, _, _ = train_set(gal, rep, n_eval); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    vscen = "S3b" if gal == GAL62 else "S3"; tens = lambda X: torch.tensor((np.array(X) - mu) / sd, dtype=torch.float32)
    net = EmbNet(Xtr.shape[1], len(gal)); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); best, best_sd = -1, None
    def emb(Q):
        with torch.no_grad(): return net.f(torch.tensor((Q - mu) / sd, dtype=torch.float32)).numpy()
    def window(a, g):
        g = min(g, len(a)); s0 = rng.integers(0, len(a) - g + 1); return a[s0:s0 + g].mean(0)
    for it in range(1, steps + 1):
        net.train()
        if mode == "simclr":
            idx = rng.choice(len(recs), min(64, len(recs)), replace=False); gs = [int(rng.choice([n_eval // 4, n_eval // 2, n_eval])) for _ in idx]
            v1 = tens([window(recs[i], g) for i, g in zip(idx, gs)]); v2 = tens([window(recs[i], g) for i, g in zip(idx, gs)])
            loss = nt_xent(net(v1)[0], net(v2)[0])
        else:
            X, Y, D_ = [], [], []
            for (c, j), arrs in pool.items():
                for _ in range(2):
                    X.append(window(arrs[rng.integers(len(arrs))], int(rng.choice([n_eval // 4, n_eval // 2, n_eval])))); Y.append(c); D_.append(j)
            X, Y, D_ = tens(X), torch.tensor(Y), torch.tensor(D_)
            adv = mode == "triplet_adv"; p = it / steps; lam = 0.1 * (2 / (1 + np.exp(-10 * p)) - 1) if adv else 0.0
            z, dl = net(X, lam); loss = batch_hard(z, Y, D_) + (F.cross_entropy(dl, D_) if adv else 0.0)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 150 == 0:
            net.eval(); Mt = dict(name="_emb_tmp", fit_transform=lambda g_, r_, n_, sc0=None: emb); _TF.pop(("_emb_tmp", vscen, rep, n_eval), None)
            for k_ in [k for k in _SM if k[0] == "_emb_tmp"]: _SM.pop(k_)
            yv, Sv, _ = scores_m(Mt, vscen, D_VAL, rep, n_eval); gv, iv = gen_imp(yv, Sv)
            v = roc_auc_score(np.r_[np.ones(len(gv)), np.zeros(len(iv))], np.r_[gv, iv])
            if v > best: best, best_sd = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_sd); net.eval(); print(f"  {mode} seed {seed}, gallery {gal}: best validation AUC {best*100:.3f}")
    return emb
_NETS = {}
def make_emb(seed, mode):
    def fit_transform(gal, rep, n, scen=None):
        key = (tuple(gal), rep, seed, mode)
        if key not in _NETS: _NETS[key] = train_embedding(gal, rep, seed, mode)
        return _NETS[key]
    return fit_transform
P5_NAMES = []; LAB5 = {"triplet": "P5a triplet", "triplet_adv": "P5b triplet + adversarial", "simclr": "P5c unsupervised contrastive"}
for mode in ["triplet", "triplet_adv", "simclr"]:
    for seed in [0, 1, 2]:
        nm = f"{LAB5[mode]} (seed {seed})"; P5_NAMES.append(nm)
        run_method(dict(name=nm, fit_transform=make_emb(seed, mode)), quiet=True)
D5 = pd.DataFrame(ALLP); D5 = D5[D5.method.isin(P5_NAMES)].copy(); D5["family"] = D5.method.str.replace(r" \(seed \d\)", " (mean of 3 seeds)", regex=True)
M5 = D5.groupby(["family", "scenario", "operating_point"], sort=False)[["acc", "AUC", "GAR", "FAR", "worst_pair_FAR", "pairs_accepted"]].mean()
print("\n=== P5 — TEST (%), mean of 3 seeds (every seed is kept in ALLP and judged in P10) ===\n" + M5.round(3).to_string())
for fam in D5.family.unique():
    for r in M5.loc[fam].reset_index().to_dict("records"): ALLP.append(dict(method=fam, **r))
print("\n=== P5 vs BASELINE at the SAME validation GAR ===")
print(compare([BASE["name"]] + list(D5.family.unique())).to_string())
print("note: cross-distance SUPERVISED contrastive learning (X1/X2) and physics-inspired noise / multipath augmentation (L2/L6/L7)"
      " were already run in the paper notebook under the same protocol and are not repeated here.")
