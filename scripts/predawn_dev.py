"""Rule for Himawari at night: clear-sky curves, reference by pixel, season and time, thresholds matched to the VIIRS classes of 2023 at about 01:40 (docs/PREDAWN_PLAN.md)."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, night as nt, night_dev as nd, night_dev2 as d2, night_map as nm, predawn as pd_
SLOT = ("2100", "0140", "0300", "pre"); ERAH = {"2100": 12, "0140": 17, "0300": 19, "pre": 19}


class Era(nd.Era):
    """ERA5 of one hour (12, 17 or 19 UTC) for all months."""
    def __init__(s, months, hour):
        if hour == 17: super().__init__(months); return
        s.d, s.T, s.w, s.t2 = {}, [], [], []; HH = s.H = np.array([0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 5790.]); n = 0
        for m in months:
            f = np.load(glob.glob(f"ph/**/era{hour}_{m}.npz", recursive=True)[0]); Z = f["Z"] / nd.G0; T = f["T"].astype(np.float32)
            for k, d in enumerate(f["d"]):
                z, t = Z[k][::-1], T[k][::-1]; o = np.empty((len(HH),) + z.shape[1:], np.float32)
                for h, x in enumerate(HH): i = np.clip((z < x).sum(0), 1, len(z) - 1); z0, z1 = np.take_along_axis(z, i[None] - 1, 0)[0], np.take_along_axis(z, i[None], 0)[0]; t0, t1 = np.take_along_axis(t, i[None] - 1, 0)[0], np.take_along_axis(t, i[None], 0)[0]; o[h] = t0 + (t1 - t0) * (x - z0) / (z1 - z0)
                s.d[str(d)] = n; n += 1; s.T.append(o); s.w.append(f["w"][k].astype(np.float32)); s.t2.append(None)


def geometry():
    """2 km land pixels with their view angle and the model orography."""
    g = pd_.coarse(); q = np.load("p/px.npz"); g["zc"] = np.bincount(g["inv"], d2.coarse(q)) / g["n"]; c = np.cos(np.radians(g["la"])) * np.cos(np.radians(g["lo"] - 140.7)); g["vz"] = np.degrees(np.arctan2(np.sqrt(1 - c ** 2), c - 6371 / 42164)); g["z500"] = q["z"]; return g


def load(slot, months=nm.MONTHS):
    D, T, d = [], [], []
    for m in months: f = np.load(glob.glob(f"ph/**/h_{m}.npz", recursive=True)[0]); D.append(f["D" + slot]); T.append(f["T" + slot]); d += f["d"].astype(str).tolist()
    return np.concatenate(D), np.concatenate(T), np.array(d)


def raw(slot, g, qd=None, qt=None, months=nm.MONTHS):
    """D, B13 minus the temperature at the hidden-cloud height, B13 minus air temperature, water path; or the anomalies when the curves are given."""
    D, T, d = load(slot, months); E = Era(months, ERAH[slot]); H4, fz, sec = np.maximum(4000, g["z"] + 2000), np.exp(-(g["z"] - g["zc"]) / 2200), 1 / np.cos(np.radians(g["vz"])); n, P = D.shape; S, X4, XA = (np.full((n, P), np.nan, np.float32) for _ in range(3))
    for i, x in enumerate(d): t4, w = E.at(x, g["la"], g["lo"], H4); ta, _ = E.at(x, g["la"], g["lo"], np.maximum(g["z"], 0)); b = T[i] / 2. + 190; S[i], X4[i], XA[i] = w * fz * sec, b - t4, b - ta
    v = (D > -128) & np.isfinite(S); return D / 10., X4, XA, S, v, d


def viirs(g, y0="2023", lo_=80, hi_=120):
    """VIIRS classes of the looks taken between 01:20 and 02:00 JST, summed on the 2 km pixels: night, valid, visible, low, hidden."""
    O = {}; P = len(g["r"])
    for k in range(nt.NCH):
        f = np.load(glob.glob(f"yn/**/yn{k}.npz", recursive=True)[0]); y, dd, ss = f["y"], f["d"].astype(str), f["s"].astype(str); inv = g["inv"][d2.CH[k]]; cache = {}
        for i in np.flatnonzero(np.char.startswith(dd, y0)):
            m = f"{dd[i][:4]}-{dd[i][4:6]}"; s = ss[i]
            if (s, m) not in cache:
                h = np.load(glob.glob(f"nx/**/n{k}_{s}_{m}.npz", recursive=True)[0]); ps = pd.read_csv(glob.glob(f"nx/**/pass_{s}_{m}.csv", recursive=True)[0], dtype={"day": str, "first": str}); t = ps["first"].str.zfill(7); cache = {(s, m): ({x: n for n, x in enumerate(h["d"].astype(str))}, h["K"], {(a, b): int(c[:2]) * 60 + int(c[2:4]) + 3 - 900 for a, b, c in zip(ps.day, ps["pass"], t)})}
            ix, K, tm = cache[s, m]; tt = np.array([tm.get((dd[i], n), -999) for n in range(5)])[np.clip(K[ix[dd[i]]], 0, 4)]; w = (y[i] < 255) & (tt >= lo_) & (tt <= hi_)
            if not w.any(): continue
            a = O.setdefault((dd[i], s), np.zeros((3, P), np.float32)); c = y[i][w]; j = inv[w]; a[0] += np.bincount(j, minlength=P); a[1] += np.bincount(j[c < 2], minlength=P); a[2] += np.bincount(j[c == 1], minlength=P)
    return O


def main():
    g = geometry(); P = len(g["r"]); V = viirs(g); print("OUT VIIRS looks within 20 minutes of 01:40 in 2023:", len(V), flush=True); D, X4, XA, S, v, d = raw("0140", g); ix = {x: i for i, x in enumerate(d)}; A2 = lambda s: np.stack([np.ones_like(s), s, s * s / 100], -1); hill = g["z"] >= 400  # noqa: E731
    # clear-sky curves from pixels that VIIRS calls clear at the same time
    R = []
    for (x, s), a in V.items(): i = ix[x]; w = np.flatnonzero((a[0] >= .8 * g["n"]) & (g["n"] >= 12) & v[i]); R.append(pd.DataFrame(dict(i=i, p=w, vis=a[1][w] / a[0][w], low=a[2][w] / np.maximum(a[1][w], 1), hid=1 - a[1][w] / a[0][w], D=D[i, w], X4=X4[i, w], XA=XA[i, w], S=S[i, w])))
    R = pd.concat(R, ignore_index=True); c = R[(R.vis > .95) & (R.low == 0) & (R.X4 > 3) & (R.D < 9)]; print("OUT matched 2 km looks", len(R), "clear", len(c)); qd = np.linalg.lstsq(A2(c.S.to_numpy()), c.D, rcond=None)[0]; qt = np.linalg.lstsq(A2(c.S.to_numpy()), c.XA, rcond=None)[0]
    for _ in range(6): e = c.D - A2(c.S.to_numpy()) @ qd; k = abs(e - e.median()) < 1.2; qd = np.linalg.lstsq(A2(c.S.to_numpy()[k]), c.D[k], rcond=None)[0]; e = c.XA - A2(c.S.to_numpy()) @ qt; k = abs(e - e.median()) < 5; qt = np.linalg.lstsq(A2(c.S.to_numpy()[k]), c.XA[k], rcond=None)[0]
    print("OUT curves: D =", np.round(qd, 4).tolist(), " B13-Tair =", np.round(qt, 4).tolist())
    # hidden: which offset gives the hidden share of VIIRS
    for o in (-2, -1, 0, 1, 2, 3, 4, 5): h = R.X4 < o; print("OUT hidden if B13 < T4 %+d: share %.3f (VIIRS %.3f), agreement %.3f, corr %.3f" % (o, h.mean(), R.hid.mean(), (h == (R.hid > .5)).mean(), np.corrcoef(h, R.hid)[0, 1]))
    # reference from all years
    A = np.where(v, D - A2(S) @ qd, np.nan); C = np.where(v, XA - A2(S) @ qt, np.nan); mon = np.array([int(x[4:6]) for x in d]); Ai, Ci = np.clip(np.round(np.nan_to_num(A, nan=-9) * 20), -127, 127).astype(np.int8), np.clip(np.round(np.nan_to_num(C, nan=-60) * 2), -127, 127).astype(np.int8)
    for off in (2,):
        use = v & (X4 > off) & (abs(Ai.astype(np.int16)) < 50) & (Ci > -16); a0, c0 = nm.reference(Ai, Ci, use, mon); print("OUT references: missing %.4f" % np.isnan(a0).mean(), "A quantiles by month", {m + 5: np.round(np.nanquantile(a0[m] / 20, [.05, .5, .95]), 2).tolist() for m in range(6)}, "C medians", np.round(np.nanmedian(c0, 1) / 2, 1).tolist())
    R["m"] = mon[R.i] - 5; R["A"], R["C"] = A[R.i, R.p] - a0[R.m, R.p] / 20, C[R.i, R.p] - c0[R.m, R.p] / 2; R["hill"] = hill[R.p]; w = R[(R.vis >= .8) & (R.X4 > 2) & R.A.notna()]; print("OUT visible in both:", len(w), "VIIRS low share %.3f (hills %.3f)" % (w.low.mean(), w.low[w.hill].mean())); bA, bC = pd.cut(w.A, [-20, -4, -3, -2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2, 3, 5, 30]), pd.cut(w.C, [-60, -12, -8, -6, -4, -2, 0, 3, 30]); print("OUT mean VIIRS low fraction\nOUT " + w.pivot_table(index=bA, columns=bC, values="low", aggfunc="mean").round(2).to_string().replace("\n", "\nOUT ")); print("OUT " + w.pivot_table(index=bA, columns=bC, values="low", aggfunc="size").to_string().replace("\n", "\nOUT "))
    n = w.groupby("p").size(); keep = n[n >= 25].index
    def line(nm_, L):
        L = np.asarray(L, float); f = pd.DataFrame(dict(p=w.p.to_numpy(), L=L, y=w.low.to_numpy())).groupby("p").mean().loc[keep]; zb = pd.cut(pd.Series(g["z"][f.index], index=f.index), [0, 200, 400, 600, 800, 1000, 1250, 1500, 2000, 4000]); f2 = f - f.groupby(zb, observed=True).transform("mean"); h = w.hill.to_numpy(); y = w.low.to_numpy(); print("OUT", nm_, "| share %.3f (VIIRS %.3f), hills %.3f (%.3f) | look corr %.3f rmse %.3f | pixel shares corr %.3f, equal elevation %.3f, slope %.2f" % (L.mean(), y.mean(), L[h].mean(), y[h].mean(), np.corrcoef(L, y)[0, 1], np.sqrt(((L - y) ** 2).mean()), f.corr().iloc[0, 1], f2.corr().iloc[0, 1], np.polyfit(f2.L, f2.y, 1)[0]), flush=True)
    for a in (-.4, -.6, -.8, -1, -1.2, -1.5):
        for cc in (-60, -6, -5, -4): line(f"hard a {a} c {cc}", (w.A < a) | ((w.C < cc) & (w.A < 2)))
    so = lambda a0, a1, c0, c1: np.maximum(np.clip((a0 - w.A) / (a0 - a1), 0, 1), np.where(w.A < 2, np.clip((c0 - w.C) / (c0 - c1), 0, 1), 0))  # noqa: E731
    for p in ((-.2, -1.2, -4, -8), (-.3, -1.5, -4, -8), (-.2, -1.8, -4, -8), (-.4, -1.4, -4, -8), (-.3, -2, -4, -8), (0, -1.5, -4, -8), (-.2, -1.5, -3, -7), (-.2, -1.5, -5, -9)): line(f"soft {p}", so(*p))


if __name__ == "__main__": main()
