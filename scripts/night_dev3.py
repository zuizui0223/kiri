"""Clear-sky reference of each pixel and season, hard and soft rules, and the daytime product at the same airports: 2023 only (docs/NIGHT_PLAN.md)."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, night as nt, night_dev as nd, night_dev2 as d2
QD, QT = (-0.3548, 0.0258, 0.0576), (-3.9406, -0.0403, -0.0532)          # clear-sky curves of night_dev2 (run 52261469209)
cur = lambda q, s: q[0] + q[1] * s + q[2] * s ** 2 / 100  # noqa: E731


def reference(x, key, need=40):
    """Mode of A over the looks of the same pixel within a month of the season (repeated median within 1 K), and the median C of the looks near that mode."""
    a = x[(x["T"] > x.T4) & (abs(x.A) < 2.5) & (x.C > -8)][[key, "m", "A", "C"]]; O = []
    for m in range(5, 11):
        g = a[a.m.between(m - 1, m + 1)]; c = pd.Series(0., index=g[key].unique())
        for _ in range(4): k = abs(g.A - g[key].map(c).to_numpy()) < 1; c = g[k].groupby(key).A.median()
        k = abs(g.A - g[key].map(c).to_numpy()) < .7; h = g[k].groupby(key); O.append(pd.DataFrame(dict(m=m, a0=c, c0=h.C.median(), n=h.size())).rename_axis(key).reset_index())
    o = pd.concat(O); o = o[o.n >= need]; y = x.merge(o, on=[key, "m"], how="left"); y["A1"], y["C1"] = y.A - y.a0, y.C - y.c0; return y, o


def day(px, S, months):
    """The published daytime classes at the airports at 15:00 JST with the report of that hour."""
    R = []; q = np.load("p/px.npz")
    for m in months:
        f = glob.glob(f"y/**/m_{m}.npz", recursive=True)
        if not f: continue
        t = pd.to_datetime(np.load(f[0])["t"], format="ISO8601").tz_convert(None); w = np.flatnonzero(t.hour == 6); Y = np.full((len(w),) + px.shape, 255, np.uint8)
        for k in range(nt.NCH):
            u = (px >= d2.CH[k][0]) & (px <= d2.CH[k][-1])
            if u.any(): Y[:, u] = np.load(glob.glob(f"y/**/c{k}_{m}.npz", recursive=True)[0])["y"][w][:, px[u] - d2.CH[k][0]]
        low, val, hid = (Y == 1).sum(2), (Y < 255).sum(2), (Y == 2).sum(2)
        for a, b in zip(*np.nonzero(val >= 5)): R.append((b, t[w[a]], low[a, b] / val[a, b], hid[a, b] / val[a, b]))
    r = pd.DataFrame(R, columns=["p", "t", "L", "H"]); return nd.match(r, nd.reports(), S)


def main():
    rng = np.random.default_rng(1); M = [f"2023-{m:02d}" for m in range(5, 11)]; q = np.load("p/px.npz"); z = q["z"]; zc = d2.coarse(q); la, lo = sj.latc(q["i"]), sj.lonc(q["j"]); B = [(0, 200), (200, 600), (600, 1000), (1000, 1500), (1500, 3800)]; px = np.sort(np.concatenate([rng.choice(np.flatnonzero((z >= a) & (z < b)), 4000, replace=False) for a, b in B])); E = nd.Era(M); x = d2.weather(d2.pull(px, M), la[px], lo[px], z[px], zc[px], E); x["z"] = z[px][x.p]
    b = x[x.R < 255]; clr = np.full((7, len(px)), np.nan)
    for k, m in enumerate(range(5, 11)): g = b[b.m.between(m - 1, m + 1)].groupby("p").R; n = g.size(); c = g.quantile(.12)[n >= 10]; clr[k, c.index] = c
    r = clr[x.m - 5, x.p]; x["bright"] = np.where((x.R < 255) & (r <= 60), ((x.R > r + 16) & (x.R > 30)).astype(float), np.nan); x["A"], x["C"] = x.D - cur(QD, x.sw), x["T"] - x.Ta - cur(QT, x.sw)
    x["hv"] = x.day.astype(int) % 2; y, o = reference(x, "p"); print("OUT pixel references: found %.3f" % (y.a0.notna().mean()), "by month (median, sd over pixels)", {int(m): (round(g.a0.median(), 2), round(g.a0.std(), 2), round(g.c0.median(), 1), round(g.c0.std(), 1)) for m, g in o.groupby("m")}); h0, h1 = (reference(x[x.hv == h], "p", 20)[1].set_index(["p", "m"]) for h in (0, 1)); j = h0.join(h1, lsuffix="0", rsuffix="1", how="inner"); print("OUT split by nights: correlation of the pixel references A %.2f, C %.2f; sd of A references %.2f" % (j.a00.corr(j.a01), j.c00.corr(j.c01), j.a00.std())); o["z"] = z[px][o.p]; print("OUT by elevation", {k: (round(g.a0.median(), 2), round(g.a0.std(), 2), round(g.c0.median(), 1), round(g.c0.std(), 1)) for k, g in o.groupby(pd.cut(o.z, [0, 200, 600, 1000, 1500, 3800]).astype(str))})
    w = y[(y["T"] > y.T4) & y.bright.notna() & y.a0.notna()]; print("OUT mountains after the pixel reference"); d2.tab(w[w.z >= 400].assign(A=w.A1, C=w.C1), "bright"); print("OUT dark looks by month after", w[w.bright == 0].groupby("m").A1.agg(["median", "std"]).round(2).to_dict("index"))
    S = pd.read_csv(glob.glob("mt/**/meta.csv", recursive=True)[0]); pp, _ = nd.pixels(S[["lat", "lon"]].to_numpy()); k = (pp >= 0).sum(1) >= 5; S, pp = S[k].reset_index(drop=True), pp[k]; ce = np.array([p[p >= 0][0] for p in pp]); L = nd.looks(pp, M); L["m"] = L.ym.str[-2:].astype(int); L = d2.weather(L, S.lat.to_numpy(), S.lon.to_numpy(), z[ce], zc[ce], E); L["A"], L["C"] = L.D - cur(QD, L.sw), L["T"] - L.Ta - cur(QT, L.sw); L, _ = reference(L, "p"); u = nd.match(L, nd.reports(), S); u = u[(u["T"] > u.T4) & u.a0.notna()]
    def soft(A, C, a0, a1, c0, c1): return np.maximum(np.clip((a0 - A) / (a0 - a1), 0, 1), np.clip((c0 - C) / (c0 - c1), 0, 1))
    s = w[w.A1 < 2]; ua = u[u.A1 < 2]; hi = (s.z >= 400).to_numpy(); B1 = (s.bright == 1).to_numpy(); n = s.groupby("p").size(); ok = n[n >= 15].index
    def line(name, L, La):
        L, La = np.asarray(L, float), np.asarray(La, float); g = lambda h: "hit %.2f false %.2f share %.2f" % (L[h & B1].mean(), L[h & ~B1].mean(), L[h].mean()); f = pd.DataFrame(dict(p=s.p.to_numpy(), L=L, B=B1)).groupby("p").mean().loc[ok]; e = 0  # noqa: E731
        zz = pd.cut(pd.Series(z[px][f.index], index=f.index), [0, 200, 400, 600, 800, 1000, 1250, 1500, 2000, 4000]); f2 = f - f.groupby(zz, observed=True).transform("mean"); st = pd.DataFrame(dict(s=ua.station.to_numpy(), L=La, low=ua.low.to_numpy())).groupby("s").agg(n=("L", "size"), L=("L", "mean"), low=("low", "mean")); st = st[st.n >= 60]; lo_, cl_ = np.average(ua.low, weights=La), np.average(ua.low, weights=1 - La); print("OUT", name, "| mountains", g(hi), "| lowland", g(~hi), "| pixel shares corr %.3f, at equal elevation %.3f" % (f.corr().iloc[0, 1], f2.corr().iloc[0, 1]), "| airports low %.3f clear %.3f diff %.3f, stations corr %.2f (%d)" % (lo_, cl_, lo_ - cl_, st.L.corr(st.low), len(st)), flush=True)
    for a in (-.8, -1, -1.2, -1.5):
        for c in (-60, -8, -6, -5): line(f"before reference a {a} c {c}", (s.A < a) | (s.C < c), (ua.A < a) | (ua.C < c)); line(f"pixel reference a {a} c {c}", (s.A1 < a) | (s.C1 < c), (ua.A1 < a) | (ua.C1 < c))
    for p in ((-.4, -1.6, -5, -9), (-.6, -1.6, -5, -9), (-.6, -2, -5, -9), (-.8, -1.8, -4, -8), (-.5, -1.5, -4, -8)): line(f"soft {p}", soft(s.A1, s.C1, *p), soft(ua.A1, ua.C1, *p))
    D = day(pp, S, M); D = D[D.H < .5]; la_, cl = np.average(D.low, weights=D.L), np.average(D.low, weights=1 - D.L); print("OUT daytime product at 15:00 JST, 2023: looks %d airports %d | low %.3f clear %.3f diff %.3f" % (len(D), D.station.nunique(), la_, cl, la_ - cl)); K = set(ua.station); D = D[D.station.isin(K)]; la_, cl = np.average(D.low, weights=D.L), np.average(D.low, weights=1 - D.L); print("OUT the same airports as at night: looks %d airports %d | low %.3f clear %.3f diff %.3f" % (len(D), D.station.nunique(), la_, cl, la_ - cl), "| automatic %.2f" % D.auto.mean())


if __name__ == "__main__": main()
