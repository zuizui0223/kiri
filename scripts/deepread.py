"""Slopes in fixed-camera photographs read with a pretrained image model (docs/DEEPREAD_PLAN.md). feat CAMERA | fit"""
import glob, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloudline as c
G1 = c.G1; NEW = {100: "Daisenji side", 99: "Hiruzen", 1058: "Aso 2011-14"}; NAME = {60: "Yakushima", 58: "Aso", 59: "Kirishima", 101: "Kuju", 68: "Daisen", 93: "Hotaka", 80: "Bandai", 74: "Rausu"}; GOOD, HARD = (60, 58, 59, 101, 68), (93, 80, 74)


def feat(no, part="0", n="1"):
    """Mean patch token of DINOv2 ViT-S/14 in every elevation patch of every photograph that was read before."""
    import torch
    from PIL import Image
    from transformers import AutoModel
    no = int(no); x = np.load(G1(f"out/{no}.npz")); F = {Path(f).stem: f for f in glob.glob(f"im/**/*.jpg", recursive=True)}; T = pd.DatetimeIndex(x["t"]); W = 960; H = Image.open(F[T[0].strftime("%Y%m%d%H%M")]).size[1]; L, _ = c.patches(no, W, H); ids = x["ids"]; sel = np.arange(len(T))[int(part)::int(n)]; assert set(ids) <= set(np.unique(L)); a, b, d, e = [int(v * 2) for v in c.BOX[no]]; d, e = min(d, W), min(e, H); w, h = (d - a) * 2 // 14 * 14, (e - b) * 2 // 14 * 14; gw, gh = w // 14, h // 14; q = L[b:b + h // 2, a:a + w // 2]; M = np.stack([(q == u).reshape(gh, 7, gw, 7).mean((1, 3)).ravel() for u in ids]).astype(np.float32); print("OUT", no, "photographs", len(T), "input", (h, w), "tokens", gh * gw, "patches", len(ids), "tokens per patch", M.sum(1).round(1).min(), M.sum(1).round(1).max(), "outside the box", int((M.sum(1) == 0).sum()), flush=True); M /= np.maximum(M.sum(1, keepdims=True), 1e-6); M = torch.tensor(M); net = AutoModel.from_pretrained("facebook/dinov2-small").eval(); mu, sd = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]; O = np.zeros((len(sel), len(ids), 384), np.float16); t0 = time.time()
    for m, i in enumerate(sel):
        t = T[i]; im = np.asarray(Image.open(F[t.strftime("%Y%m%d%H%M")]).convert("RGB")); y, k = x["shift"][i]; im = np.roll(np.roll(im, -y, 0), -k, 1)[b:b + h // 2, a:a + w // 2]; v = torch.tensor(np.asarray(Image.fromarray(im).resize((w, h), Image.BICUBIC)).copy()).permute(2, 0, 1).float() / 255
        with torch.inference_mode(): z = net(((v - mu) / sd)[None]).last_hidden_state[0, 1:]
        O[m] = (M @ z).numpy()
        if m % 100 == 0: print("TIME", m, "%.0f s" % (time.time() - t0), flush=True)
    Path("df").mkdir(exist_ok=True); np.savez_compressed(f"df/{no}.npz" if int(n) == 1 else f"df/{no}_{part}.npz", f=O, t=x["t"][sel], ids=ids, sel=sel); print("OUT done", no, "%.1f s a photograph" % ((time.time() - t0) / len(sel)))


def table(no):
    """One row per photograph and patch: likeness with the clear photographs in the deep values, the difference, and the two old values."""
    x = np.load(G1(f"out/{no}.npz")); Q = [np.load(v) for v in glob.glob(f"df/**/{no}.npz", recursive=True) or glob.glob(f"df/**/{no}_*.npz", recursive=True)]; f = np.zeros((len(x["t"]), len(x["ids"]), 384), np.float32)
    for q in Q: f[q["sel"] if "sel" in q.files else slice(None)] = q["f"]
    assert sum(len(q["t"]) for q in Q) == len(f); f /= np.linalg.norm(f, axis=2, keepdims=True); T = pd.DatetimeIndex(x["t"]); mon, hr, day = T.month.to_numpy(), T.hour.to_numpy(), T.to_numpy().astype("datetime64[h]").astype(int) / 24; own, cl = np.flatnonzero(x["own"]), x["clear"]; R = np.full(f.shape, np.nan, np.float32)
    for i in range(len(T)):
        k = own[(abs((mon[own] - mon[i] + 6) % 12 - 6) <= 1) & (abs(hr[own] - hr[i]) <= 3) & (abs(day[own] - day[i]) >= .9)]
        if len(k) >= 4: R[i] = f[k[np.argsort(-cl[k])[:10]]].mean(0)
    R /= np.linalg.norm(R, axis=2, keepdims=True); c.G1 = lambda p: G1("out/" + p); D = c.long(no); c.G1 = G1; D["lamp"] = np.log(np.clip(D.amp, .02, 3)); D["cos"] = (f * R).sum(2).ravel(); return D, (f - R).reshape(-1, 384)


def edge(g):
    h, q = g.h.to_numpy(), (g.p > .5).to_numpy(); k = np.r_[h - 25, h.max() + 25]; e = [((q & (h < a)) | (~q & (h > a))).sum() for a in k]; a = k[int(np.argmin(e))]; return 0. if a <= h.min() - 25 else 9999. if a >= h.max() + 25 else a


def score(M, k):
    """Agreement with the eye by patch and height of the cloud edge, for every camera."""
    o = {}
    for n, g in M.assign(p=M[k]).groupby("cam"):
        u = g[g.ok]; q, y = u.p > .5, u.y; pe = q.mean() * y.mean() + (1 - q.mean()) * (1 - y.mean()); e = g.groupby(["id", "sec"]).apply(lambda v: pd.Series(dict(auto=edge(v), eye=v.base.iloc[0], lo=v.h.min() - 25, hi=v.h.max() + 25))); cl = lambda v: np.clip(np.where(v == 0, e.lo, np.where(v == 9999, e.hi, v)), e.lo, e.hi); d = abs(cl(e.auto) - cl(e.eye)); part = (e.eye > e.lo) & (e.eye < e.hi); o[NAME[n]] = dict(agree=100 * (q == y).mean(), kappa=((q == y).mean() - pe) / (1 - pe), eye=100 * y.mean(), auto=100 * q.mean(), edge=d[part].median(), n=len(u))  # noqa: E731, B023
    return pd.DataFrame(o).T


def learn(X, y, w): from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; return make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=3000)).fit(X, y, logisticregression__sample_weight=w)  # noqa: E702


def fit():
    """D1 and D2: one camera left out."""
    from sklearn.decomposition import PCA
    import joblib
    Y = c.truth(); A, Z = [], []
    for n in NAME: D, z = table(n); D["row"] = np.arange(len(D)); m = D.merge(Y, on=["cam", "t", "sec"]); m = m[m.rho.notna() & m.cos.notna()]; A.append(m); Z.append(z[m.row]); print("OUT", NAME[n], "patches with an eye reading", len(m), "photographs", m.t.nunique(), flush=True)
    M, Z = pd.concat(A, ignore_index=True), np.concatenate(Z); M["y"] = np.where(M.base == 0, 1, np.where(M.base == 9999, 0, (M.h > M.base).astype(int))); M["ok"] = M.base.isin([0, 9999]) | (abs(M.h - M.base) > 25); old = M[["rho", "lamp"]].to_numpy(); V = {"old": lambda P: old, "deep": lambda P: np.c_[P, M.cos], "both": lambda P: np.c_[P, M.cos, old]}
    for k in V: M[k] = 0.
    for n in NAME:
        tr, te = ((M.cam != n) & M.ok).to_numpy(), (M.cam == n).to_numpy(); w = (1 / M[tr].groupby("cam").h.transform("size")).to_numpy(); w = w / w.mean(); P = PCA(64, random_state=1).fit(Z[tr]).transform(Z)
        for k, f in V.items(): X = f(P); M.loc[te, k] = learn(X[tr], M.y[tr], w).predict_proba(X[te])[:, 1]
    S = {k: score(M, k) for k in V}
    for k in V: print("OUT", k, "one camera left out: mean agreement %.1f, readable five %.1f" % (S[k].agree.mean(), S[k].agree[[NAME[n] for n in GOOD]].mean())); print(S[k].round(2).to_string())
    b = S["both"]; print("OUT D1", {NAME[n]: bool(b.agree[NAME[n]] >= 90 and b.edge[NAME[n]] <= 100) for n in HARD}, "D2", bool(b.agree[[NAME[n] for n in GOOD]].mean() >= S["old"].agree[[NAME[n] for n in GOOD]].mean() - 1)); Path("dr").mkdir(exist_ok=True); M.to_pickle("dr/loco.pkl"); k = M.ok.to_numpy(); w = (1 / M[k].groupby("cam").h.transform("size")).to_numpy(); pc = PCA(64, random_state=1).fit(Z[k]); X = np.c_[pc.transform(Z), M.cos, old]; joblib.dump(dict(pca=pc, model=learn(X[k], M.y[k], w / w.mean())), "dr/reader.joblib")



def check():
    """The reader of the eight cameras on three cameras it has never seen, against the eye; then every photograph of the eleven read."""
    import joblib
    K = joblib.load(G1("dr/**/reader.joblib")); Y = c.truth(); O, S = [], []
    for n in (*NAME, *NEW):
        D, Z = table(n); k = (D.rho.notna() & D.cos.notna()).to_numpy(); D["p_old"] = np.nan; D["p"] = np.nan; X = np.c_[K["pca"].transform(Z[k]), D.cos[k], D.rho[k], D.lamp[k]]; D.loc[k, "p"] = K["model"].predict_proba(X)[:, 1]; D.loc[k, "p_old"] = 1 / (1 + np.exp(9.98 * D.rho[k] + 1.99 * D.lamp[k] + 1.51)); O.append(D.drop(columns=["cos", "lamp"])); m = D.merge(Y, on=["cam", "t", "sec"]); m = m[m.p.notna()].copy(); m["y"] = np.where(m.base == 0, 1, np.where(m.base == 9999, 0, (m.h > m.base).astype(int))); m["ok"] = m.base.isin([0, 9999]) | (abs(m.h - m.base) > 25); S.append(m); print("OUT read", {**NAME, **NEW}[n], "photographs", D.t.nunique(), "hidden share old rule %.3f deep %.3f" % ((D.p_old[k] > .5).mean(), (D.p[k] > .5).mean()), flush=True)
    M = pd.concat([m for m, n in zip(S, (*NAME, *NEW)) if n in NEW], ignore_index=True); NAME.update(NEW)
    for k in ("p_old", "p"): print("OUT never seen,", k); print(score(M, k).round(2).to_string())
    Path("dr2").mkdir(exist_ok=True); pd.concat(O, ignore_index=True).to_pickle("dr2/patches.pkl")


def check15(use="98,97,92"):
    """The same reader on the three cameras of the fifteenth stage (docs/REALFOG25_PLAN.md A), against the readings of the 60 photographs each."""
    import joblib
    N15 = {k: v for k, v in {98: "Tateyama", 97: "Hiuchi", 92: "Hiuchigatake", 83: "Tateyama 2010-13"}.items() if str(k) in use.split(",")}; K = joblib.load(G1("dr/**/reader.joblib")); Y = c.truth(); O, S = [], []
    for n in N15:
        D, Z = table(n); k = (D.rho.notna() & D.cos.notna()).to_numpy(); D["p"] = np.nan; X = np.c_[K["pca"].transform(Z[k]), D.cos[k], D.rho[k], D.lamp[k]]; D.loc[k, "p"] = K["model"].predict_proba(X)[:, 1]; O.append(D.drop(columns=["cos", "lamp"])); m = D.merge(Y, on=["cam", "t", "sec"]); m = m[m.p.notna()].copy(); m["y"] = np.where(m.base == 0, 1, np.where(m.base == 9999, 0, (m.h > m.base).astype(int))); m["ok"] = m.base.isin([0, 9999]) | (abs(m.h - m.base) > 25); S.append(m); print("OUT read", N15[n], "photographs", D.t.nunique(), "bands", sorted(D.h.unique().tolist()), "read by eye", m.t.nunique(), flush=True)
    NAME.update(N15); print(score(pd.concat(S, ignore_index=True), "p").round(2).to_string()); Path("dr15").mkdir(exist_ok=True); pd.concat(O, ignore_index=True).to_pickle("dr15/patches.pkl")


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
