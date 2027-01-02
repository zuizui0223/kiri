"""Stage 37, learning from the human answers (docs/REALFOG37_PLAN.md): the threshold (M1) or the reader itself (M2), one camera left out; then forty pieces chosen at random."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloudline as c, deepread as d
from sklearn.decomposition import PCA
import joblib
CAM = [60, 58, 59, 101, 68, 93, 80, 74, 100, 99, 1058, 97, 92, 83]; H = pd.read_csv("data/human_check_2.csv"); H["t"] = pd.to_datetime(H.time); K = joblib.load(d.G1("dr/**/reader.joblib")); Y = c.truth(); A, ZA, B, ZB, T = [], [], [], [], []
for n in CAM:
    D, Z = d.table(n); D["row"] = np.arange(len(D)); ok = D.rho.notna() & D.cos.notna()
    if n in d.NAME: m = D[ok].merge(Y, on=["cam", "t", "sec"]); A.append(m); ZA.append(Z[m.row])
    h = D[ok].merge(H.drop(columns=["p"], errors="ignore"), on=["cam", "t", "pid"], suffixes=("", "_h")); B.append(h); ZB.append(Z[h.row]); q = D[ok].copy(); q["p0"] = K["model"].predict_proba(np.c_[K["pca"].transform(Z[q.row]), q.cos, q.rho, q.lamp])[:, 1]; T.append((q, Z[q.row]))
M, Z = pd.concat(A, ignore_index=True), np.concatenate(ZA); M["y"] = np.where(M.base == 0, 1, np.where(M.base == 9999, 0, (M.h > M.base).astype(int))); k = (M.base.isin([0, 9999]) | (abs(M.h - M.base) > 25)).to_numpy(); M, Z = M[k].reset_index(drop=True), Z[k]; U, W = pd.concat(B, ignore_index=True), np.concatenate(ZB); print("OUT my labels", len(M), "human pieces found", len(U), "of", len(H), U.answer.value_counts().to_dict()); assert len(U) == len(H)
U["p0"] = K["model"].predict_proba(np.c_[K["pca"].transform(W), U.cos, U.rho, U.lamp])[:, 1]; print("OUT same reading as in the key, largest difference %.4f" % abs(U.p0 - U.key_p).max()); g = (U.answer < 3).to_numpy(); U, W = U[g].reset_index(drop=True), W[g]; U["y"] = (U.answer == 0).astype(int); te = U.kind.eq("teach").to_numpy(); X = lambda P, q, z: np.c_[P.transform(z), q.cos, q.rho, q.lamp]  # noqa: E731


def reader(a, b):
    """my labels a and the human ones b, the same total weight"""
    P = PCA(64, random_state=1).fit(Z[a]); w = (1 / M[a].groupby("cam").h.transform("size")).to_numpy(); w = w / w.sum(); v = np.full(b.sum(), 1 / max(1, b.sum())); w = np.r_[w, v] * (a.sum() + b.sum()) / 2; return P, d.learn(np.r_[X(P, M[a], Z[a]), X(P, U[b], W[b])], np.r_[M.y[a], U.y[b]], w)


def cut(p, y): t = np.array([.01, .02, .03, .05, .08, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9]); s = np.array([((p > q) == y).mean() for q in t]); return float(np.median(t[s >= s.max() - 1e-9]))
def say(tag, q, y): a = (q == y).mean(); e = q.mean() * y.mean() + (1 - q.mean()) * (1 - y.mean()); print("OUT  ", tag, "| agree %d of %d (%.1f %%), kappa %.2f | human only hidden %d, reader only hidden %d" % ((q == y).sum(), len(y), 100 * a, (a - e) / (1 - e), (y & ~q).sum(), (q & ~y).sum())); return a


y = U.y.to_numpy().astype(bool); print("OUT answers by reading: p of hidden", np.quantile(U.p0[U.answer == 0], [0, .1, .25, .5, .75, 1]).round(3).tolist(), "hazy", np.quantile(U.p0[U.answer == 1], [0, .1, .25, .5, .75, 1]).round(3).tolist(), "clear", np.quantile(U.p0[U.answer == 2], [0, .1, .25, .5, .75, 1]).round(3).tolist()); m1, m2 = np.zeros(len(U), bool), np.zeros(len(U), bool)
for n in U.cam[te].unique(): o = (U.cam == n).to_numpy(); m1[o & te] = (U.p0 > cut(U.p0[te & ~o].to_numpy(), y[te & ~o])).to_numpy()[o & te]; P, L = reader((M.cam != n).to_numpy(), te & ~o); m2[o & te] = L.predict_proba(X(P, U[o & te], W[o & te]))[:, 1] > .5
print("OUT teaching pieces, camera left out"); a0, a1, a2 = (say(s, q[te], y[te]) for s, q in (("now", (U.p0 > .5).to_numpy()), ("M1 threshold", m1), ("M2 new reader", m2)))
t = cut(U.p0[te].to_numpy(), y[te]); P, L = reader(np.ones(len(M), bool), te); q2 = L.predict_proba(X(P, U, W))[:, 1]; print("OUT threshold from all teaching pieces", t); print("OUT forty at random"); b0, b1, b2 = (say(s, q[~te], y[~te]) for s, q in (("now", (U.p0 > .5).to_numpy()), ("M1 threshold", (U.p0 > t).to_numpy()), ("M2 new reader", q2 > .5))); use = {s: bool(b >= b0 and b >= .9 and a > a0) for s, a, b in (("M1", a1, b1), ("M2", a2, b2))}; print("OUT adopted", use)
R = []
for (q, z), n in zip(T, CAM): r = L.predict_proba(X(P, q, z))[:, 1]; R.append((n, 100 * (q.p0 > .5).mean(), 100 * (q.p0 > t).mean(), 100 * (r > .5).mean()))
print("OUT share of hidden, now / M1 / M2 " + "; ".join("%d %.1f %.1f %.1f" % v for v in R)); Path("s37").mkdir(exist_ok=True); joblib.dump(dict(pca=P, model=L, threshold=t, use=use), "s37/reader2.joblib")
