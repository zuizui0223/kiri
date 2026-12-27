"""Is the station result of docs/DIURNAL_PLAN.md driven by a few extreme sites? (post hoc check; aggregates only)"""
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, gk2a_hourly as gh, hima500 as hm
from scipy.stats import spearmanr
q = np.load("p/px.npz"); z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; hill = z >= 200; Lz = np.load(glob.glob("lay/**/diurnal.npz", recursive=True)[0]); full = lambda x: (lambda o: (o.__setitem__((q["i"], q["j"]), x), o)[1])(np.full((sj.NR, sj.NC), np.nan, np.float32)); D, M = full(Lz["D"]), full(Lz["F"].mean(0)); I = [gh.light(q, h) for h in ((8, 9, 10), (13, 14, 15))]; eq, em, ad = (np.full_like(D, np.nan) for _ in range(3))
for a in range(0, sj.NR, 200):
    for o in range(0, sj.NC, 200):
        s = np.s_[a:a + 200, o:o + 200]; m = hill[s] & np.isfinite(D[s]) & np.isfinite(M[s])
        if m.sum() < 400: continue
        r, rm, *li = (hm.resid(x[s], z[s], m)[0] for x in (D, M, *I)); k = np.isfinite(r) & np.isfinite(li[0]) & np.isfinite(li[1]); Z = np.stack([np.ones(k.sum()), li[0][k], li[1][k]], 1); t = np.full(k.shape, np.nan, np.float32); t[k] = r[k] - Z @ np.linalg.lstsq(Z, r[k], rcond=None)[0]; eq[s], em[s], ad[s] = r, rm, t
U = pd.read_csv(glob.glob("am/**/stations.csv", recursive=True)[0]); near = json.load(open(glob.glob("am/**/near.json", recursive=True)[0])); keep = U.id.isin(near).to_numpy(); mon = []
for f in sorted(glob.glob("am/**/am_2*.npz", recursive=True)): x = np.load(f)["x"]; t, rh = x[..., 0], x[..., 2]; v = .6108 * np.exp(17.27 * t / (t + 237.3)) * (1 - rh / 100); d = v[:, :, 6:9].mean(2) - v[:, :, 1:4].mean(2); n = np.isfinite(d).sum(1); mon.append((int(Path(f).stem[-2:]), np.where(n >= 10, np.nanmean(d, 1), np.nan), n))
B = np.stack([np.nanmean([a for k, a, _ in mon if k == m], 0) for m in gh.WARM]); T = U[keep].copy(); T["dv"] = np.where(np.isfinite(B).sum(0) >= 4, np.nanmean(B, 0), np.nan)[keep]; i, j = np.round((sj.N - T.lat) / sj.D - .5).astype(int).to_numpy(), np.round((T.lon - sj.W) / sj.D - .5).astype(int).to_numpy(); bx = lambda A: 100 * np.array([np.nanmean(A[a - 1:a + 2, b - 1:b + 2]) for a, b in zip(i, j)]); zz = np.where(z > 0, z, np.nan); T["rel"] = [e - np.nanmin(zz[a - 10:a + 11, b - 11:b + 12]) for e, a, b in zip(T.z, i, j)]; T["d"], T["m"], T["da"] = bx(eq), bx(em), bx(ad); T["dz"] = T.z - z[i, j]; T = T.dropna().reset_index(drop=True)
q5 = lambda x: np.quantile(x, [0, .05, .25, .5, .75, .95, 1]).round(3).tolist(); print("OUT stations", len(T)); [print("OUT", n, q5(T[c])) for n, c in (("dVPD kPa", "dv"), ("cloud pm-am, points", "d"), ("elevation", "z"), ("station minus pixel elevation", "dz"))]
def fit(T, cols, c="d", w=None):
    S = lambda x: (x - x.mean()) / x.std(); Z = np.column_stack([np.ones(len(T)), *(S(T[k]) for k in cols), S(T.z) ** 2]); A = np.column_stack([Z, T[c]]); y = T.dv.to_numpy(); L = lambda A: np.linalg.lstsq(A, y, rcond=None)[0]; loo = lambda A: float(np.sqrt(np.mean(((y - A @ L(A)) / (1 - np.einsum("ij,ji->i", A, np.linalg.pinv(A)))) ** 2))); ry, rc = y - Z @ L(Z), T[c].to_numpy() - Z @ np.linalg.lstsq(Z, T[c].to_numpy(), rcond=None)[0]; g = (T.lat // 2 * 1000 + T.lon // 2).to_numpy(); us = np.unique(g); rng = np.random.default_rng(0); b = []
    for _ in range(3000): w = np.concatenate([np.flatnonzero(g == u) for u in rng.choice(us, len(us))]); b.append(np.linalg.lstsq(A[w], y[w], rcond=None)[0][-1])
    return f"n {len(T)}, coef per 10 points {10 * L(A)[-1]:+.3f} ({10 * np.quantile(b, .025):+.3f} to {10 * np.quantile(b, .975):+.3f}), LOO {loo(Z):.4f} -> {loo(A):.4f}, partial r {np.corrcoef(ry, rc)[0, 1]:+.3f}, rank {spearmanr(ry, rc)[0]:+.3f}, sd dv {y.std():.3f}"
c0 = ["z", "lat", "lon", "rel"]
for n, X in (("all", T), ("below 3000 m", T[T.z < 3000]), ("below 2000 m", T[T.z < 2000]), ("below 3000 m, pixel within 100 m", T[(T.z < 3000) & (T.dz.abs() < 100)]), ("below 3000 m, |cloud| under 95%", T[(T.z < 3000) & (T.d.abs() < T.d.abs().quantile(.95))])):
    X = X.reset_index(drop=True); print("OUT", n, "|", fit(X, c0)); print("OUT", n, "| sun removed |", fit(X, c0, "da"))
X = T[T.z < 3000].reset_index(drop=True); print("OUT below 3000 m, mean cloud also in the baseline |", fit(X, [*c0, "m"]))
e = []
for k in range(len(X)): Y = X.drop(index=k).reset_index(drop=True); S = np.column_stack([np.ones(len(Y)), Y.z, Y.z ** 2 / 1000, Y.lat, Y.lon, Y.rel, Y.d]); e.append(10 * np.linalg.lstsq(S / S.std(0).clip(1e-9) if False else S, Y.dv, rcond=None)[0][-1])
print("OUT leave-one-station-out range of the coefficient", np.round([min(e), max(e)], 3))
