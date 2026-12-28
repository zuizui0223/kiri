"""Does the night rule of V1.9 hold in every month and region? Airport reports by month and latitude, and where the rule breaks in winter (reports by the two anomalies). SEASON=cold for November-April. Aggregates only."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, night as nt, night_dev as nd, night_dev2 as d2, night_map as nm, night_score as ns


def main():
    import night_dev3 as d3
    S = pd.read_csv(glob.glob("mt/**/meta.csv", recursive=True)[0]); px, z = nd.pixels(S[["lat", "lon"]].to_numpy()); k = (px >= 0).sum(1) >= 5; S, px = S[k].reset_index(drop=True), px[k]; M = nm.MONTHS; r = nd.looks(px, M); C = key = None; a0 = np.full((6,) + px.shape, np.nan, np.float32); c0 = a0.copy()
    for c in range(nt.NCH):
        w = (px >= d2.CH[c][0]) & (px <= d2.CH[c][-1])
        if not w.any(): continue
        f = np.load(glob.glob(f"yn/**/yn{c}.npz", recursive=True)[0]); kk = [a + b for a, b in zip(f["d"].astype(str), f["s"].astype(str))]
        if key is None: key = {a: n for n, a in enumerate(kk)}; C = np.full((len(kk),) + px.shape, 255, np.uint8)
        C[:, w] = f["y"][:, px[w] - d2.CH[c][0]]; g = np.load(glob.glob(f"st/**/n_{c}.npz", recursive=True)[0]); a0[:, w], c0[:, w] = g["a0"][:, px[w] - d2.CH[c][0]] / 20., g["c0"][:, px[w] - d2.CH[c][0]] / 2.
    val, low, hid = (C < 255).sum(2), (C == 1).sum(2), (C == 2).sum(2); i = np.array([key.get(a + b, -1) for a, b in zip(r.day, r.sat)]); ok = i >= 0; r, i = r[ok].copy(), i[ok]; n = val[i, r.p]; r["L"], r["H"] = low[i, r.p] / np.maximum(n, 1), hid[i, r.p] / np.maximum(n, 1); r = r[n >= 5].reset_index(drop=True); r["mm"] = r.day.str[4:6].astype(int); r["m"] = nm.pm(r.mm.to_numpy()); E = nd.Era(M); q = np.load("p/px.npz"); zc = d2.coarse(q); ce = np.array([p[p >= 0][0] for p in px]); r = d2.weather(r, S.lat.to_numpy(), S.lon.to_numpy(), z[ce], zc[ce], E); r["A"] = r.D - nm.cur(nm.QD, r.sw) - np.nanmean(a0, 2)[r.m - 5, r.p]; r["C"] = r["T"] - r.Ta - nm.cur(nm.QT, r.sw) - np.nanmean(c0, 2)[r.m - 5, r.p]; x = nd.match(r, nd.reports(), S); D = d3.day(px, S, M); D["m"] = nm.pm((D.t + pd.Timedelta(hours=9)).dt.month.to_numpy()); same = set(x.station) & set(D.station); x, D = x[x.station.isin(same)], D[D.station.isin(same)]; lat = S.set_index("station").lat; x["lat"], D["lat"] = x.station.map(lat), D.station.map(lat)
    def f(u): u = u[u.H < .5]; return (len(u), u.L.mean(), np.average(u.low, weights=u.L), np.average(u.low, weights=1 - u.L), u.low.mean()) if len(u) > 100 and 0 < u.L.mean() < 1 else None
    print("OUT season", "cold" if nm.WINTER else "warm", "airports", len(same))
    for n_, a, b in (("Japan", 24, 46), ("south of 34N", 24, 34), ("34-38N", 34, 38), ("north of 38N", 38, 46)):
        for m in (*range(5, 11), 0):
            u, v = (X[X.lat.between(a, b) & ((X.m == m) | (m == 0))] for X in (x, D)); p, w = f(u), f(v); mo = "all" if m == 0 else str((m + 5) % 12 + 1 if nm.WINTER else m)
            if p and w: print("OUT %-13s month %-3s| night: n %5d, called low %.2f, reported low cloud when low %.2f, when clear %.2f, difference %.2f (mean report %.2f) | day: n %5d, called low %.2f, %.2f, %.2f, difference %.2f" % (n_, mo, p[0], p[1], p[2], p[3], p[2] - p[3], p[4], w[0], w[1], w[2], w[3], w[2] - w[3]))
    x["warm"] = x["T"] > x.T4; w = x[x.warm & x.A.notna()]; bA, bC = pd.cut(w.A, [-20, -4, -3, -2, -1.5, -1, -.5, 0, .5, 1, 2, 3, 5, 30]), pd.cut(w.C, [-60, -15, -10, -8, -6, -4, -2, 0, 2, 30]); print("OUT mean reported low cloud by the two anomalies\nOUT " + w.pivot_table(index=bA, columns=bC, values="low", aggfunc="mean").round(2).to_string().replace("\n", "\nOUT ")); print("OUT " + w.pivot_table(index=bA, columns=bC, values="low", aggfunc="size").to_string().replace("\n", "\nOUT ")); g = w[w.low == 0]; print("OUT reports without low cloud: A quantiles by month", {int((m + 5) % 12 + 1 if nm.WINTER else m): np.round(v.A.quantile([.05, .25, .5, .75, .95]), 2).tolist() for m, v in g.groupby("m")}, "| C", {int((m + 5) % 12 + 1 if nm.WINTER else m): np.round(v.C.quantile([.05, .25, .5, .75, .95]), 1).tolist() for m, v in g.groupby("m")}); print("OUT called low because of A < -1: %.3f; only because it is cold (C < -6): %.3f of the visible looks" % ((w.A < -1).mean(), ((w.A >= -1) & (w.A < 2) & (w.C < -6)).mean())); print("OUT reference A at the airports by month: median", np.round(np.nanmedian(a0, (1, 2)), 2).tolist(), "C", np.round(np.nanmedian(c0, (1, 2)), 1).tolist())


if __name__ == "__main__": main()
