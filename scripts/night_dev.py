"""How the night-time bands behave over clear land and under low cloud: 2023 only (docs/NIGHT_PLAN.md). Aggregates only."""
import glob, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import map_coordinates as mc
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, night as nt
SATS = ("j01", "j02", "npp"); G0 = 9.80665


def reports(cap=2000):
    """Low-cloud amount (0-1, layers with base at or below cap m) and upper-layer amount of every airport report."""
    a = pd.read_pickle(glob.glob("mt/**/mt.pkl", recursive=True)[0]).drop_duplicates(["station", "t"]).copy(); clr = a.metar.str.contains(r"\b(?:CAVOK|SKC|NCD|CLR|NSC)\b", na=False); a["low"] = np.where(clr, 0., np.nan); a["up"] = np.where(clr, 0., np.nan); a["auto"] = a.metar.str.contains(r"\bAUTO\b", na=False)
    for i in range(1, 5): c = a[f"skyc{i}"].map(dict(FEW=1.5, SCT=3.5, BKN=6, OVC=8)) / 8; h = pd.to_numeric(a[f"skyl{i}"], errors="coerce") * .3048; k = c.notna() & h.notna(); a["low"] = np.fmax(a.low, np.where(k, np.where(h <= cap, c, 0.), np.nan)); a["up"] = np.fmax(a.up, np.where(k, np.where(h > cap, c, 0.), np.nan))
    vv = a.metar.str.contains(r"\bVV\d{3}\b", na=False); a.loc[vv, "low"] = 1.; a["vis"] = pd.to_numeric(a.vsby, errors="coerce") * 1.609; return a.dropna(subset=["low"])[["station", "t", "low", "up", "auto", "vis"]]


class Era:
    """ERA5 at 02 JST of each night: temperature at given heights, water vapour, 2 m temperature."""
    def __init__(s, months):
        s.d, s.T, s.w, s.t2 = {}, [], [], []; HH = s.H = np.array([0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 5790.]); n = 0
        for m in months:
            f = np.load(glob.glob(f"nx/**/era_{m}.npz", recursive=True)[0]); Z = f["Z"] / G0; T = f["T"].astype(np.float32)
            for k, d in enumerate(f["d"]):
                z, t = Z[k][::-1], T[k][::-1]; o = np.empty((len(HH),) + z.shape[1:], np.float32)      # from 1000 hPa upwards
                for h, x in enumerate(HH): i = np.clip((z < x).sum(0), 1, len(z) - 1); z0, z1 = np.take_along_axis(z, i[None] - 1, 0)[0], np.take_along_axis(z, i[None], 0)[0]; t0, t1 = np.take_along_axis(t, i[None] - 1, 0)[0], np.take_along_axis(t, i[None], 0)[0]; o[h] = t0 + (t1 - t0) * (x - z0) / (z1 - z0)
                s.d[str(d)] = n; n += 1; s.T.append(o); s.w.append(f["w"][k].astype(np.float32)); s.t2.append(f["t2"][k].astype(np.float32))

    def at(s, day, la, lo, H):
        """Temperature at heights H (m) and column water vapour at the points."""
        n = s.d[day]; c = [(46.25 - la) / .25, (lo - 121.75) / .25]; h = np.interp(H, s.H, np.arange(len(s.H))); return mc(s.T[n], [h, *c], order=1), mc(s.w[n], c, order=1)


def pixels(P):
    """Indices of the land pixels around points: 3 x 3, -1 where there is none."""
    q = np.load("p/px.npz"); fl = np.full((sj.NR, sj.NC), -1, np.int64); fl[q["i"], q["j"]] = np.arange(len(q["z"])); i, j = ((sj.N - P[:, 0]) / sj.D).astype(int), ((P[:, 1] - sj.W) / sj.D).astype(int); return np.stack([fl[np.clip(i + a, 0, sj.NR - 1), np.clip(j + b, 0, sj.NC - 1)] for a in (-1, 0, 1) for b in (-1, 0, 1)], 1), q["z"]


def looks(px, months, sats=SATS):
    """All looks at groups of pixels (n x 9): mean I4-I5 (K), I5 (K), zenith angle, start time of the pass."""
    ch = np.array_split(np.arange(np.load("p/px.npz")["z"].size), nt.NCH); R = []
    for m in months:
        for s in sats:
            F = glob.glob(f"nx/**/pass_{s}_{m}.csv", recursive=True)
            if not F: continue
            T0 = pd.read_csv(F[0], dtype={"day": str, "first": str}).set_index(["day", "pass"])["first"].str.zfill(7).to_dict(); d = None; A = {}
            for c in range(nt.NCH):
                w = (px >= ch[c][0]) & (px <= ch[c][-1])
                if not w.any(): continue
                f = np.load(glob.glob(f"nx/**/n{c}_{s}_{m}.npz", recursive=True)[0]); d = f["d"].astype(str)
                for n in "DTVK": A.setdefault(n, np.full((len(d),) + px.shape, dict(D=-128).get(n, 255), np.int16))[:, w] = f[n][:, px[w] - ch[c][0]]
            v = A["V"] <= 50; n = v.sum(2); mean = lambda x: np.where(v, x, 0).sum(2) / np.maximum(n, 1); D, T, V, K = mean(A["D"]) / 10, mean(A["T"]) / 2 + 190, mean(A["V"]), np.where(v, A["K"], -1).max(2)  # noqa: E731
            for a, b in zip(*np.nonzero(n >= 5)): R.append((s, m, d[a], b, D[a, b], T[a, b], V[a, b], T0.get((d[a], K[a, b]), "")))
    r = pd.DataFrame(R, columns="sat ym day p D T V first".split()); f = r["first"].str; r["t"] = pd.to_datetime(r.day) + pd.to_timedelta(f[:2].astype(int) * 60 + f[2:4].astype(int) + 3, unit="min"); return r


def match(r, rep, S):
    """Nearest report within 30 minutes."""
    r = r.sort_values("t").copy(); r["station"] = S.station.to_numpy()[r.p]; b = rep.sort_values("t"); r["t"] = r.t.astype("datetime64[ns]"); b["t"] = b.t.astype("datetime64[ns]"); return pd.merge_asof(r, b, on="t", by="station", direction="nearest", tolerance=pd.Timedelta("30min")).dropna(subset=["low"])


def main():
    M = [f"2023-{m:02d}" for m in range(5, 11)]; S = pd.read_csv(glob.glob("mt/**/meta.csv", recursive=True)[0]); px, z = pixels(S[["lat", "lon"]].to_numpy()); k = (px >= 0).sum(1) >= 5; S, px = S[k].reset_index(drop=True), px[k]; E = Era(M); r = looks(px, M); x = match(r, reports(), S); print("OUT looks at airports", len(r), "with a report", len(x), "airports", x.station.nunique(), "automatic reports %.2f" % x.auto.mean(), "low amount mean %.2f" % x.low.mean())
    la, lo, el = (S[c].to_numpy()[x.p] for c in ("lat", "lon", "elev")); x["w"], x["T4"], x["Ts"] = np.nan, np.nan, np.nan
    for d, g in x.groupby("day").groups.items():
        i = x.index.get_indexer(g); t4, w = E.at(d, la[i], lo[i], np.full(len(i), 4000.)); ts, _ = E.at(d, la[i], lo[i], np.maximum(el[i], 0)); x.loc[g, "T4"], x.loc[g, "w"], x.loc[g, "Ts"] = t4, w, ts
    x["sw"] = x.w / np.cos(np.radians(x.V)); x["dT"] = x["T"] - x.Ts; x.to_pickle("dev.pkl"); c = x[(x.low == 0) & (x.up == 0)]; print("OUT reports without any cloud", len(c)); print("OUT clear: I4-I5 by water vapour along the view"); b = pd.cut(c.sw, [0, 15, 25, 35, 45, 55, 65, 80, 120]); print(c.groupby(b).agg(n=("D", "size"), D=("D", "median"), lo=("D", lambda v: v.quantile(.1)), hi=("D", lambda v: v.quantile(.9)), dT=("dT", "median"), dlo=("dT", lambda v: v.quantile(.1))).round(2).to_string().replace("\n", "\nOUT "))
    o = x[(x.low >= .7)]; print("OUT overcast or broken low cloud"); b = pd.cut(o.sw, [0, 15, 25, 35, 45, 55, 65, 80, 120]); print("OUT " + o[o["T"] > o.T4].groupby(pd.cut(o[o["T"] > o.T4].sw, [0, 15, 25, 35, 45, 55, 65, 80, 120])).agg(n=("D", "size"), D=("D", "median"), lo=("D", lambda v: v.quantile(.1)), hi=("D", lambda v: v.quantile(.9)), dT=("dT", "median")).round(2).to_string().replace("\n", "\nOUT "))
    c2 = c[(c.dT > -8)]; A = np.column_stack([np.ones(len(c2)), c2.sw, c2.sw ** 2 / 100]); q = np.linalg.lstsq(A, c2.D, rcond=None)[0]
    for _ in range(5): e = c2.D - A @ q; k = abs(e - e.median()) < 1.5; q = np.linalg.lstsq(A[k], c2.D[k], rcond=None)[0]
    print("OUT clear-sky curve D = %.3f + %.4f sw + %.4f sw^2/100" % tuple(q), "scatter %.2f K" % np.std((c2.D - A @ q)[k])); x["A"] = x.D - (q[0] + q[1] * x.sw + q[2] * x.sw ** 2 / 100); x["warm"] = x["T"] > x.T4
    print("OUT mean low-cloud amount (and number) by anomaly of I4-I5 and warmth of I5"); bA = pd.cut(x.A, [-20, -6, -5, -4, -3, -2.5, -2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2, 3, 5, 30]); bT = pd.cut(x["T"] - x.T4, [-100, 0, 5, 10, 15, 20, 50]); print("OUT " + x.pivot_table(index=bA, columns=bT, values="low", aggfunc="mean").round(2).to_string().replace("\n", "\nOUT ")); print("OUT " + x.pivot_table(index=bA, columns=bT, values="low", aggfunc="size").to_string().replace("\n", "\nOUT "))
    v = x[x.warm]
    for th in (-.5, -1, -1.5, -2, -2.5, -3):
        for hi in (1.5, 2, 3): u = v[v.A < hi]; L = u.A < th; print("OUT threshold", th, "cirrus", hi, "low %.3f clear %.3f difference %.3f" % (u.low[L].mean(), u.low[~L].mean(), u.low[L].mean() - u.low[~L].mean()), "share low %.2f" % L.mean(), "low cloud reported (>=5/8) called low %.2f; none reported called low %.2f" % (L[u.low >= .7].mean(), L[u.low < .1].mean()), "hidden %.2f" % (1 - len(u) / len(x)))
    print("OUT by satellite", x[x.warm].groupby("sat").agg(n=("A", "size"), clear=("A", lambda a: a[x.loc[a.index, "low"] == 0].median()), over=("A", lambda a: a[x.loc[a.index, "low"] >= .7].median())).round(2).to_dict("index")); print("OUT manual against automatic reports", v.groupby("auto").apply(lambda g: (len(g), round(g.low[g.A < -1.5].mean(), 3), round(g.low[(g.A >= -1.5) & (g.A < 2)].mean(), 3))).to_dict())


if __name__ == "__main__": main()
