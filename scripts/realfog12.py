"""Real fog, twelfth stage: how far from a photographed slope do its fitted values hold (docs/REALFOG12_PLAN.md). reach CAMERAS"""
import glob, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloudline as c, realfog9 as r9, realfog10 as r10, realfog11 as r11
from realfog6 import ramp
G1, lo, si = c.G1, r11.lo, r11.si; NM = {**r11.NAME, 100: "Daisen, Daisenji side", 99: "Hiruzen", 93: "Hotaka", 80: "Bandai", 74: "Rausu"}; H = {100: 720, 99: 720, 93: 540, 80: 540, 74: 720, 68: 540}; r10.NM.update(NM)


def rows(no, pat):
    """Photographs of one camera by elevation band: hidden, fog after the correction for distance, v1.1 at the same hour."""
    X = [dict(np.load(f)) for f in sorted(glob.glob(pat, recursive=True))]; t = pd.DatetimeIndex(np.concatenate([x["t"] for x in X])) + pd.Timedelta("9h"); fog = np.concatenate([x["fog"] for x in X]); n, z = X[0]["no"], X[0]["z"]; D = pd.read_pickle(G1("cb/**/patches.pkl")); D = D[(D.cam == no) & D.p.notna()].copy(); D["t0"] = D.t.dt.floor("h"); L, _ = c.patches(no, 960, H[no]); d = c.elevation(no, 960, H[no])[1]; D["d"] = D.pid.map({u: float(np.median(d[L == u])) / 1000 for u in np.unique(L[L > 0])}); q = np.flatnonzero(n == no); o = []
    for h in np.sort(D.h.unique()): w = np.exp(-.5 * ((z[q] - h) / 50) ** 2); w /= w.sum(); o.append(pd.DataFrame(dict(h=h, t0=t, v11=fog[:, q] @ w, zm=float(z[q] @ w))))
    D = D.merge(pd.concat(o), on=["h", "t0"]); R = [c.ratio("47821099999", range(2005, 2015)), c.ratio("47818099999", range(2013, 2023)), c.ratio("47690099999", range(2013, 2023))]; w = D.t0.dt.month.between(5, 10).to_numpy(); D["hid"] = (D.p > .5).astype(float); D["seen"] = D.hid * np.mean([f(D.d.to_numpy(float), w) for f in R], 0); print("OUT", NM[no], "photographs", D.t.nunique(), str(D.t.min())[:10], str(D.t.max())[:10], "distance %.1f-%.1f km" % (D.d.min(), D.d.max()), "bands", int(D.h.min()), int(D.h.max()), "pixel elevation minus band %.0f to %.0f" % ((D.zm - D.h).min(), (D.zm - D.h).max())); return D


def reach(cams):
    """T2: the shift found at Karasugasen (camera 68) on the other slopes of the massif, and the own shift of every slope."""
    K = pickle.load(open(G1("r11/**/fit.pkl"), "rb")); F, P = K["F"], K["pos"]; out = {}
    for no in map(int, cams.split(",")):
        M = rows(no, "cm/**/m_*.npz"); pos = r9.centre(no, c.POS) if no in r9.SITE else (lambda a, d: (c.POS[no][0] + d * np.cos(np.radians(a)) / 111200, c.POS[no][1] + d * np.sin(np.radians(a)) / (111320 * np.cos(np.radians(c.POS[no][0])))))(*c.VIEW[no][:2]); km = {NM[k]: round(float(np.hypot((v[0] - pos[0]) * 111.2, (v[1] - pos[1]) * 111.32 * np.cos(np.radians(pos[0])))), 1) for k, v in P.items()}; M["fit"] = r11.put(M, F[68]); own = r11.fit(M); M["own"] = r11.put(M, own); e = {}
        for k in ("v11", "fit", "own"): T = r10.table(M[M.t0.dt.hour.isin([9, 12, 15])], k); a = T.iloc[0]; e[k] = np.mean([abs(a.topM - a.top), abs(a.midM - a.mid)]); print("OUT", NM[no], k, "level error %.1f" % e[k], a.round(2).to_dict())
        print("OUT 6 h and 18 h", M[M.t0.dt.hour.isin([6, 18])].groupby(M.t0.dt.hour)[["seen", "v11", "fit"]].mean().mul(100).round(1).to_dict("index")); A = r11.level(own, M); out[no] = dict(own=A, fit68=K["A"][68], km=km[NM[68]]); print("OUT T2", NM[no], "distance to Karasugasen %.1f km" % km[NM[68]], "error %.1f -> %.1f" % (e["v11"], e["fit"]), "at least 25 %% smaller: %s" % bool(e["fit"] <= .75 * e["v11"]), "| own shift %.2f, Karasugasen %.2f, difference %.2f" % (A, K["A"][68], A - K["A"][68]), "parameters", np.round(own["p"], 2).tolist()); wk = M.t0.dt.to_period("W").astype(str); G = {k: x for k, x in M.groupby(wk)}; ks = list(G); rng = np.random.default_rng(12); b = [r11.level(r11.fit(x), x) for x in (pd.concat([G[ks[i]] for i in rng.integers(0, len(ks), len(ks))]) for _ in range(100))]; print("OUT own shift 95%% %.2f to %.2f" % tuple(np.quantile(b, [.025, .975]))); Path("r12").mkdir(exist_ok=True); M.to_pickle(f"r12/rows{no}.pkl")
    pickle.dump(out, open("r12/reach.pkl", "wb"))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
