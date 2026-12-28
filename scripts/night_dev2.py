"""Night bands against moonlight on sample land pixels, and against airports, with water vapour reduced to the elevation of the pixel: 2023 only (docs/NIGHT_PLAN.md)."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import uniform_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, night as nt, night_dev as nd
CH = np.array_split(np.arange(1535865), nt.NCH)


def coarse(q):
    """Mean elevation of the 0.25-degree surroundings (sea as 0), standing for the model orography."""
    z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; return uniform_filter(z, 71)[q["i"], q["j"]]


def pull(px, months, sats=nd.SATS, moon=True):
    """Looks of single pixels: day, satellite, D, T, V and the moonlight reflectance of the same pass."""
    c = np.searchsorted([k[0] for k in CH], px, "right") - 1; R = []
    for m in months:
        for s in sats:
            F = glob.glob(f"nx/**/pass_{s}_{m}.csv", recursive=True)
            if not F: continue
            ps = pd.read_csv(F[0], dtype={"day": str, "orbit": int}); orb = ps.set_index(["day", "pass"]).orbit.to_dict(); A = {}; d = db = None
            for k in np.unique(c):
                w = np.flatnonzero(c == k); f = np.load(glob.glob(f"nx/**/n{k}_{s}_{m}.npz", recursive=True)[0]); d = f["d"].astype(str)
                for n in "DTVK": A.setdefault(n, np.zeros((len(d), len(px)), np.int16))[:, w] = f[n][:, px[w] - CH[k][0]]
                g = glob.glob(f"nb/**/b{k}_{s}_{m}.npz", recursive=True) if moon else []
                if g: g = np.load(g[0]); db = g["d"].astype(str); [A.setdefault(n, np.full((len(db), len(px)), 255, np.int16)).__setitem__((slice(None), w), g[n][:, px[w] - CH[k][0]]) for n in "RO"]
            v = (A["V"] <= 50) & (A["D"] > -128); r = np.full(v.shape, 255, np.int16)
            if db is not None:
                O = np.array([[orb.get((a, b), -1) % 250 for b in range(4)] for a in d]); o = np.take_along_axis(O, np.clip(A["K"], 0, 3), 1)
                for a, x in enumerate(d):
                    b = np.flatnonzero(db == x)
                    if len(b): r[a] = np.where(A["O"][b[0]] == o[a], A["R"][b[0]], 255)
            a, b = np.nonzero(v); R.append(pd.DataFrame(dict(day=d[a], sat=s, m=int(m[-2:]), y=int(m[:4]), p=b, D=A["D"][a, b] / 10, T=A["T"][a, b] / 2 + 190, V=A["V"][a, b], R=r[a, b])))
    return pd.concat(R, ignore_index=True)


def weather(x, la, lo, z, zc, E):
    """Adds T4 (temperature at the hidden-cloud height), Ta (air at the pixel's elevation) and sw (water vapour above the pixel along the view)."""
    T4, Ta, w = (np.full(len(x), np.nan, np.float32) for _ in range(3)); p = x.p.to_numpy()
    for d, i in x.groupby("day").indices.items(): q = p[i]; T4[i], w[i] = E.at(d, la[q], lo[q], np.maximum(4000, z[q] + 2000)); Ta[i], _ = E.at(d, la[q], lo[q], np.maximum(z[q], 0))
    x["T4"], x["Ta"], x["sw"] = T4, Ta, w * np.exp(-(z - zc)[p] / 2200) / np.cos(np.radians(x.V.to_numpy())); return x


def tab(x, val, a=(-20, -4, -3, -2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2, 3, 5, 30), c=(-60, -20, -15, -12, -10, -8, -6, -4, -2, 0, 3, 30)):
    A, C = pd.cut(x.A, a), pd.cut(x.C, c); print("OUT " + x.pivot_table(index=A, columns=C, values=val, aggfunc="mean").round(2).to_string().replace("\n", "\nOUT ")); print("OUT " + x.pivot_table(index=A, columns=C, values=val, aggfunc="size").to_string().replace("\n", "\nOUT "), flush=True)


def main():
    rng = np.random.default_rng(1); M = [f"2023-{m:02d}" for m in range(5, 11)]; q = np.load("p/px.npz"); z = q["z"]; zc = coarse(q); la, lo = sj.latc(q["i"]), sj.lonc(q["j"]); B = [(0, 200), (200, 600), (600, 1000), (1000, 1500), (1500, 3800)]; px = np.sort(np.concatenate([rng.choice(np.flatnonzero((z >= a) & (z < b)), 4000, replace=False) for a, b in B])); E = nd.Era(M); x = weather(pull(px, M), la[px], lo[px], z[px], zc[px], E); x["z"] = z[px][x.p]; print("OUT looks", len(x), "with moonlight", int((x.R < 255).sum()), flush=True)
    # moonlight: the daytime rule (dark 12 % of the same pixel and season, +0.08, > 0.15)
    b = x[x.R < 255]; clr = np.full((7, len(px)), np.nan)
    for k, m in enumerate(range(5, 11)): g = b[b.m.between(m - 1, m + 1)].groupby("p").R; n = g.size(); c = g.quantile(.12)[n >= 10]; clr[k, c.index] = c
    r = clr[x.m - 5, x.p]; x["bright"] = np.where((x.R < 255) & (r <= 60), ((x.R > r + 16) & (x.R > 30)).astype(float), np.nan); print("OUT dark reference of moonlight: median %.2f, pixels without (light or few looks) %.2f" % (np.nanmedian(clr) / 200, np.mean(~(clr[3] <= 60))), "bright share %.2f" % x.bright.mean())
    # clear-sky curves from pixels that are dark under the moon
    warm = x["T"] > x.T4; c = x[warm & (x.bright == 0) & (x.D < 9)]; A = lambda s: np.column_stack([np.ones(len(s)), s, s ** 2 / 100])  # noqa: E731
    qd = np.linalg.lstsq(A(c.sw), c.D, rcond=None)[0]
    for _ in range(6): e = c.D - A(c.sw) @ qd; k = abs(e - e.median()) < 1.2; qd = np.linalg.lstsq(A(c.sw)[k], c.D[k], rcond=None)[0]
    x["A"] = x.D - A(x.sw) @ qd; c = x[warm & (x.bright == 0) & (abs(x.A) < 1)]; dT = c["T"] - c.Ta; qt = np.linalg.lstsq(A(c.sw), dT, rcond=None)[0]
    for _ in range(6): e = dT - A(c.sw) @ qt; k = abs(e - e.median()) < 5; qt = np.linalg.lstsq(A(c.sw)[k], dT[k], rcond=None)[0]
    x["C"] = x["T"] - x.Ta - A(x.sw) @ qt; print("OUT clear curves: D =", np.round(qd, 4).tolist(), " T5-Tair =", np.round(qt, 4).tolist()); x["zb"] = pd.cut(x.z, [0, 200, 600, 1000, 1500, 3800], labels=[f"{a}-{b}" for a, b in B]); w = x[warm & x.bright.notna()]
    print("OUT anomalies on dark (clear) and bright (cloud) looks, by elevation"); print("OUT " + w.groupby(["zb", "bright"], observed=True).agg(n=("A", "size"), A10=("A", lambda v: v.quantile(.1)), A50=("A", "median"), A90=("A", lambda v: v.quantile(.9)), C10=("C", lambda v: v.quantile(.1)), C50=("C", "median"), C90=("C", lambda v: v.quantile(.9))).round(2).to_string().replace("\n", "\nOUT "))
    print("OUT by month, dark looks:", w[w.bright == 0].groupby("m").agg(A=("A", "median"), C=("C", "median"), s=("A", "std")).round(2).to_dict("index")); print("OUT by satellite, dark looks:", w[w.bright == 0].groupby("sat").agg(A=("A", "median"), C=("C", "median")).round(2).to_dict("index")); print("OUT by zenith angle, dark looks:", w[w.bright == 0].groupby(pd.cut(w[w.bright == 0].V, [-1, 15, 30, 40, 50])).agg(A=("A", "median"), C=("C", "median")).round(2).to_dict("index"))
    for n, s in (("400 m or higher", w[w.z >= 400]), ("below 400 m", w[w.z < 400])): print("OUT share bright under the moon by anomalies,", n); tab(s, "bright")
    print("OUT cold side (hidden by the height rule): share bright", round(float(x[~warm].bright.mean()), 2)); xx = x[warm & (x.A < 2)]
    # airports
    S = pd.read_csv(glob.glob("mt/**/meta.csv", recursive=True)[0]); pp, _ = nd.pixels(S[["lat", "lon"]].to_numpy()); k = (pp >= 0).sum(1) >= 5; S, pp = S[k].reset_index(drop=True), pp[k]; r = nd.match(nd.looks(pp, M), nd.reports(), S); ce = np.array([p[p >= 0][0] for p in pp]); r = weather(r, S.lat.to_numpy(), S.lon.to_numpy(), z[ce], zc[ce], E); r["A"] = r.D - A(r.sw) @ qd; r["C"] = r["T"] - r.Ta - A(r.sw) @ qt; u = r[(r["T"] > r.T4)]; print("OUT airports: mean reported low-cloud amount by anomalies"); tab(u, "low")
    # rules
    print("OUT rules: low if A < a or C < c (not hidden: warm and A < 2)"); s = xx[xx.bright.notna()]; hi = s.z >= 400; ua = u[u.A < 2]; bl = (s.p // 40).to_numpy() if False else s.p.to_numpy(); fr = lambda L: pd.DataFrame(dict(p=bl, L=L, B=s.bright.to_numpy())).groupby("p").mean()  # noqa: E731
    for a in (-.8, -1, -1.2, -1.5, -2):
        for cc in (-60, -14, -12, -10, -8, -6):
            L, La = ((s.A < a) | (s.C < cc)).to_numpy(), ((ua.A < a) | (ua.C < cc)).to_numpy(); B1 = (s.bright == 1).to_numpy(); g = lambda h: "hit %.2f false %.2f share %.2f/%.2f" % (L[h & B1].mean(), L[h & ~B1].mean(), L[h].mean(), B1[h].mean()); f = fr(L); n = pd.Series(bl).value_counts(); f = f[n.reindex(f.index) >= 15]; print("OUT a %.1f c %d | mountains %s | lowland %s | pixel shares corr %.2f | airports low %.3f clear %.3f diff %.3f share %.2f" % (a, cc, g(hi.to_numpy()), g(~hi.to_numpy()), f.corr().iloc[0, 1], ua.low[La].mean(), ua.low[~La].mean(), ua.low[La].mean() - ua.low[~La].mean(), La.mean()), flush=True)
    st = ua.assign(L=((ua.A < -1.2) | (ua.C < -10)).astype(float)).groupby("station").agg(n=("L", "size"), L=("L", "mean"), low=("low", "mean")); st = st[st.n >= 80]; print("OUT airports with 80 looks", len(st), "correlation of shares", round(float(st.L.corr(st.low)), 2))


if __name__ == "__main__": main()
