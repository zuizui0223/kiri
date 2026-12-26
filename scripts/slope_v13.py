"""V1.3: clouds detected in image position, then moved with a smooth, gap-filled cloud-top height (docs/SLOPE_V13_PLAN.md).
heights MONTH | classify p0|p2 K | dev MONTH | choose | full MONTH | stats K | merge"""
import sys, glob, re, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sat_contact as sc, slope_japan as sj, slope_v1 as sv, slope_v12_full as v12, hima500 as hm

DELTA = (0, 300, 600, 900, 1200); HO = [23, 1, 3, 6]; WARM = (5, 6, 7, 8, 9, 10)


def window(G): return int(G["R"].min()) - 15, int(G["R"].max()) + 15, int(G["C"].min()) - 15, int(G["C"].max()) + 15


def heights(month):
    import fsspec, h5py
    G = v12.geo(); r0, r1, c0, c1 = window(G); m = np.load(glob.glob(f"o/**/m_{month}.npz", recursive=True)[0]); T = pd.to_datetime(m["t"], format="ISO8601")
    def one(q):
        t, s = q; B = sv.B[int(s)]
        for _ in range(3):
            try:
                sc.H9 = B; import requests
                r = requests.get(B, params={"list-type": 2, "prefix": f"AHI-L2-FLDK-Clouds/{t:%Y/%m/%d/%H%M}/"}, timeout=60); k = [x for x in re.findall(r"<Key>([^<]+)</Key>", r.text) if "AHI-CHGT_" in x or "CLOUD_HEIGHT" in x]
                if not k: return None
                with fsspec.filesystem("http", block_size=2 ** 20, skip_instance_cache=True).open(f"{B}/{k[0]}") as fh, h5py.File(fh) as f: h = np.asarray(f["CldTopHght" if "CldTopHght" in f else next(v for v in f if "hght" in v.lower() or "height" in v.lower())][r0:r1, c0:c1], np.float32)
                return np.where(np.isfinite(h) & (h > 0), np.clip(np.round(h / 50), 1, 255), 0).astype(np.uint8)
            except Exception as e: err = e  # noqa: BLE001
        print("OUT FAIL", t, type(err).__name__, str(err)[:80], flush=True); return None
    with ThreadPoolExecutor(6) as ex: H = list(ex.map(one, zip(T, m["s"])))
    ok = np.array([h is not None for h in H]); z = np.zeros((r1 - r0, c1 - c0), np.uint8); Path("hh").mkdir(exist_ok=True); np.savez_compressed(f"hh/hh_{month}.npz", h=np.stack([z if h is None else h for h in H]), ok=ok, t=m["t"], s=m["s"]); print("OUT", month, "heights", int(ok.sum()), "of", len(ok), "valid share %.3f" % np.mean([(h > 0).mean() for h in H if h is not None]))


def classify(v, k):
    q = np.load("p/px.npz"); P = len(np.array_split(np.arange(len(q["z"])), sv.NCH)[k]); sav = lambda n, y, e, mo: [(Path(f"cl/{m[:4]}").mkdir(parents=True, exist_ok=True), np.savez_compressed(f"cl/{m[:4]}/{n}_{m}_{k}.npz", y=y[e[i]:e[i + 1]])) for i, m in enumerate(mo)]  # noqa: E731
    if True:
        F = sorted(glob.glob(f"o/**/c{k}_*.npz", recursive=True)); mo = [re.search(r"(\d{4}-\d\d)\.npz", f)[1] for f in F]; assert len(F) == 68, len(F); M = [np.load(re.sub(r"c\d+_", "m_", f)) for f in F]
        a = np.concatenate([np.load(f)["a"] for f in F]); hi = np.concatenate([np.unpackbits(np.load(f)["h"], axis=1)[:, :P] for f in F]).astype(bool); t = pd.to_datetime(np.concatenate([m["t"] for m in M]), format="ISO8601"); sat = np.concatenate([m["s"] for m in M]); hod = np.asarray(t.hour); j = t + pd.Timedelta(hours=9); mon = np.asarray(j.month); half = np.asarray((j.tz_convert(None) - pd.Timestamp("2020-08-01")).days // 10 % 2).astype(bool); e = np.cumsum([0] + [len(m["t"]) for m in M])
        def cls(sel): y = np.full(a.shape, 255, np.uint8); [np.copyto(y, sj.classify(a, hi, hod, mon, sel & (sat == s)), where=(sel & (sat == s))[:, None]) for s in (8, 9)]; return y
        y = cls(np.ones(len(t), bool)); sav(v, y, e, mo); print("OUT", v, k, a.shape, "low %.3f" % (y[y < 255] == 1).mean(), flush=True); del y
        if v == "p0": y = cls(half); w = cls(~half); np.copyto(y, w, where=(~half)[:, None]); del w; sav("ph", y, e, mo); del y


class Mover:
    """Moves an image-position cloud mask to the ground below the clouds."""
    def __init__(s, G, q):
        s.G = G; s.r0, s.r1, s.c0, s.c1 = window(G); la, lo, z = G["la"], G["lo"], G["z"]; e = .01; Ra, Ca = sj.nav(la + e, lo, z); Ro, Co = sj.nav(la, lo + e, z); a, b, c, d = (Ra - G["R"]) / e, (Ro - G["R"]) / e, (Ca - G["C"]) / e, (Co - G["C"]) / e; det = a * d - b * c
        s.ula, s.ulo = ((d * G["dR"] - b * G["dC"]) / det).astype(np.float32), ((a * G["dC"] - c * G["dR"]) / det).astype(np.float32)          # degrees on the ground per metre of height
        s.i, s.j = q["i"].astype(np.int32), q["j"].astype(np.int32); s.full = np.full((sj.NR, sj.NC), -1, np.int32); s.full[s.i, s.j] = np.arange(len(z)); s.zz = np.zeros((sj.NR, sj.NC), np.float32); s.zz[s.i, s.j] = z
        n = np.zeros((s.r1 - s.r0, s.c1 - s.c0), np.float32); k = np.zeros_like(n); r, c = np.round(G["R"]).astype(int) - s.r0, np.round(G["C"]).astype(int) - s.c0; np.add.at(n, (r, c), z); np.add.at(k, (r, c), 1); s.zi = np.where(k > 0, n / np.maximum(k, 1), 0)

    def field(s, h8):
        from scipy.ndimage import gaussian_filter as gf
        h = h8.astype(np.float32) * 50; v = ((h8 > 0) & (h > s.zi) & (h <= np.maximum(4000, s.zi + 2000))).astype(np.float32); num, den = 1e-4 * (s.zi + 1200), np.full_like(h, 1e-4)
        for sg, w in ((1, 1.), (3, .1), (8, .01)): num = num + w * gf(h * v, sg); den = den + w * gf(v, sg)
        return num / den

    def index(s, S, off, delta):
        """For every ground pixel, the pixel whose image position shows the cloud above it (-1: none)."""
        from scipy.ndimage import map_coordinates as mc
        G = s.G; z = G["z"]; R, C = G["R"] + off[0] - s.r0, G["C"] + off[1] - s.c0; H = z.copy()
        for _ in range(6): H = np.maximum(mc(S, [R + G["dR"] * (H - z), C + G["dC"] * (H - z)], order=1, mode="nearest") + delta, z)
        zg = z
        for _ in range(4): gi, gj = s.i - s.ula * (H - zg) / sj.D, s.j + s.ulo * (H - zg) / sj.D; a, b = np.clip(np.round(gi).astype(np.int32), 0, sj.NR - 1), np.clip(np.round(gj).astype(np.int32), 0, sj.NC - 1); zg = s.zz[a, b]
        return s.full[a, b], H

    def apply(s, y0, y2, ix): m = np.where(ix >= 0, y0[ix], 255); return np.where(y0 >= 2, y0, np.where(m <= 1, m, np.where(m == 255, y2, y0))).astype(np.uint8)


def cube(v, month): F = [glob.glob(f"cl/**/{v}_{month}_{k}.npz", recursive=True)[0] for k in range(sv.NCH)]; return np.concatenate([np.load(f)["y"] for f in F], 1)


def setup(month):
    q = np.load("p/px.npz"); G = v12.geo(); M = Mover(G, q); h = np.load(glob.glob(f"hh/**/hh_{month}.npz", recursive=True)[0]); T = pd.to_datetime(h["t"], format="ISO8601"); O = v12.offsets(); return M, h, T, [O[(f"{t:%Y-%m}", int(s), t.hour)] for t, s in zip(T, h["s"])]


def dev(month):
    """10:30 only: counts for every height offset."""
    M, h, T, off = setup(month); y0, y2 = cube("p0", month), cube("p2", month); assert len(y0) == len(T); HH = h["h"]; V = ["V1.2", *DELTA]; P = y0.shape[1]; K, N = np.zeros((len(V), P), np.uint16), np.zeros((len(V), P), np.uint16); mv = []
    for i in np.flatnonzero(np.asarray(T.hour) == 1):
        S = M.field(HH[i]) if h["ok"][i] else None
        for k, d in enumerate(V):
            if d == "V1.2" or S is None: y = y2[i]
            else:
                ix, H = M.index(S, off[i], d); y = M.apply(y0[i], y2[i], ix)
                if d == 0: mv.append((float((H - M.G["z"])[y0[i] == 1].mean()), float((ix < 0).mean())))
            K[k] += y == 1; N[k] += y < 255
    Path("dv").mkdir(exist_ok=True); np.savez_compressed(f"dv/d_{month}.npz", K=K, N=N); print("OUT", month, "mean cloud height above ground, share without a land pixel", np.nanmean(mv, 0).round(3), "low share", dict(zip(V, (K.sum(1) / N.sum(1)).round(4))))


def grid_ratio(x, G, q, hill):
    """Mean step between neighbours across 2-km image cell borders over the mean step inside cells."""
    f = np.full((sj.NR, sj.NC), np.nan, np.float32); f[q["i"], q["j"]] = np.where(hill, x, np.nan); o = []
    for v, ax in ((G["R"], 0), (G["C"], 1)): c = np.full((sj.NR, sj.NC), -9, np.int32); c[q["i"], q["j"]] = np.round(v); d, b = abs(np.diff(f, axis=ax)), np.diff(c, axis=ax) != 0; k = np.isfinite(d); o.append(float(d[k & b].mean() / d[k & ~b].mean()))
    return o


def choose():
    """Offset by Sentinel-2 (development), then Landsat for that offset only (test), 10:30."""
    import fine100 as ff, fine_japan
    assert fine_japan.NEW                                                    # adds the four untrained mountains to ff.RG
    from scipy.ndimage import uniform_filter
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); G = v12.geo(); z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; hill = z >= 200; V = ["V1.2", *DELTA]; K, N = {}, {}
    for f in sorted(glob.glob("dv/**/d_*.npz", recursive=True)): m = int(f[-6:-4]); g = np.load(f); K[m] = K.get(m, 0) + g["K"].astype(np.float32); N[m] = N.get(m, 0) + g["N"].astype(np.float32)
    def layer(k, ms): n = np.stack([N[m][k] for m in ms]); v = np.where((n >= 15).all(0), (np.stack([K[m][k] for m in ms]) / np.maximum(n, 1)).mean(0), np.nan); o = np.full((sj.NR, sj.NC), np.nan, np.float32); o[q["i"], q["j"]] = v; return o
    A = {v: layer(k, range(6, 12)) for k, v in enumerate(V)}; W = {v: layer(k, WARM) for k, v in enumerate(V)}; S, C = np.zeros_like(z), np.zeros_like(z)
    for f in glob.glob("s2o/**/s2_*.npz", recursive=True): g = np.load(f); S += g["s"]; C += g["c"]
    S = np.where((C > 0) & (z > 0), S / np.maximum(C, 1), np.nan); cc = lambda x, y: float(np.corrcoef(x, y)[0, 1]); rows, sh = [], []  # noqa: E731
    for a in range(0, sj.NR, 200):
        for o in range(0, sj.NC, 200):
            s = np.s_[a:a + 200, o:o + 200]; m = hill[s] & np.isfinite(S[s]) & np.logical_and.reduce([np.isfinite(A[v][s]) for v in V])
            if m.sum() < 400: continue
            rs = hm.resid(S[s], z[s], m)[0]; k0 = np.isfinite(rs); rows.append(dict(lat=int(sj.N - 1 - a / 200), lon=int(sj.W + o / 200), **{str(v): cc(hm.resid(A[v][s], z[s], m)[0][k0], rs[k0]) for v in V}))
            if 8 < a and a + 208 < sj.NR and 8 < o and o + 208 < sj.NC:
                for v in V:
                    for dy in range(-3, 4):
                        for dx in range(-2, 3):
                            x = A[v][a + dy:a + 200 + dy, o + dx:o + 200 + dx]; e = m & np.isfinite(x)
                            if e.sum() > 300: y = hm.resid(x, z[s], e)[0]; e &= np.isfinite(y) & k0; sh.append((str(v), dy, dx, cc(y[e], rs[e])))
    D = pd.DataFrame(rows); mu = D[[str(v) for v in V]].mean(); best = max(DELTA, key=lambda v: mu[str(v)]); gr = (D.lat // 2 * 1000 + D.lon // 2).to_numpy(); X = pd.DataFrame(sh, columns="v dy dx r".split()).groupby(["v", "dy", "dx"]).r.mean()
    def bt(x, g): u = pd.DataFrame(dict(x=np.asarray(x, float), g=np.asarray(g))).dropna().groupby("g").x.agg(["sum", "count"]); ix = rng.integers(0, len(u), (10000, len(u))); b = u["sum"].to_numpy()[ix].sum(1) / u["count"].to_numpy()[ix].sum(1); return float(np.nanmean(x)), *map(float, np.quantile(b, [.025, .975])), int((np.asarray(x) > 0).sum()), int(np.isfinite(x).sum())
    F = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）、{x[3]}/{x[4]}"; gz = {v: grid_ratio(W[v][q["i"], q["j"]], G, q, q["z"] >= 200) for v in V}; nm = {v: "V1.2" if v == "V1.2" else f"Δ{v} m" for v in V}  # noqa: E731
    md = ["# V1.3：10:30での選択と判定", "", "手順：docs/SLOPE_V13_PLAN.md", "", f"## Δの選択（Sentinel-2、開発用、{len(D)}区画）", "", "|方法|相関|最もよく合う位置（南北, 東西）|そのときの相関|格子模様の比（南北, 東西）|", "|---|---:|---|---:|---|"] + [f"|{nm[v]}|{mu[str(v)]:.4f}|{X[str(v)].idxmax()}|{X[str(v)].max():.4f}|{gz[v][0]:.3f}、{gz[v][1]:.3f}|" for v in V] + ["", f"選んだΔ：**{best} m**。V1.2との差 {F(bt((D[str(best)] - D['V1.2']).to_numpy(), gr))}（開発用データなので検証には数えない）", ""]
    R, sl = [], []; use = {"V1.2": W["V1.2"], "V1.3": W[best]}
    for key, (_, w, so, e, n) in ff.RG.items():
        g = np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0]); ls = g["ls"]; Hh, Ww = ls.shape; m = (g["tree"] >= .8) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & np.isfinite(ls) & (g["t_z"] >= 200); ag = lambda x: x.reshape(Hh // 5, 5, Ww // 5, 5).sum((1, 3)); n_ = ag(m.astype(float)); y = np.where(n_ >= 13, ag(np.where(m, ls, 0)) / np.maximum(n_, 1), np.nan); i, j = int(round((sj.N - n) / sj.D)), int(round((w - sj.W) / sj.D)); s = np.s_[i:i + Hh // 5, j:j + Ww // 5]; zz = z[s]  # noqa: E731
        P = {k: v[s] for k, v in use.items()}; m = (zz >= 200) & np.isfinite(y) & np.logical_and.reduce([np.isfinite(v) for v in P.values()])
        if m.sum() < 150: continue
        yr, pr = hm.resid(y, zz, m)[0], {k: hm.resid(v, zz, m)[0] for k, v in P.items()}
        def hp(v, k): b = uniform_filter(m.astype(float), k); return np.where(m & (b > .5), v - uniform_filter(np.where(m, np.nan_to_num(v), 0), k) / np.maximum(b, 1e-8), np.nan)
        for me, k in (("標高を除いた差", 0), ("約2.5 km", 5), ("約5 km", 10)):
            yy = hp(yr, k) if k else yr; pp = {a: hp(v, k) if k else v for a, v in pr.items()}; mm = m & np.isfinite(yy) & np.logical_and.reduce([np.isfinite(v) for v in pp.values()])
            if mm.sum() >= 100: R.append(dict(region=key, g=f"{int(so) // 2}_{int(w) // 2}", metric=me, **{a: cc(v[mm], yy[mm]) for a, v in pp.items()}))
        for nme, L in use.items():
            for dy in range(-3, 4):
                for dx in range(-2, 3):
                    v = L[s[0].start + dy:s[0].stop + dy, s[1].start + dx:s[1].stop + dx]
                    if v.shape == zz.shape: e_ = m & np.isfinite(v); r = hm.resid(v, zz, e_)[0]; e_ &= np.isfinite(r) & np.isfinite(yr); sl.append((nme, dy, dx, cc(r[e_], yr[e_])))
    E = pd.DataFrame(R); Y = pd.DataFrame(sl, columns="v dy dx r".split()).groupby(["v", "dy", "dx"]).r.mean(); res = {me: bt((g["V1.3"] - g["V1.2"]).to_numpy(), g.g) for me, g in E.groupby("metric", sort=False)}; a, b = res["約5 km"], res["約2.5 km"]; go = a[0] > 0 and a[1] >= -.005 and b[0] >= 0
    md += ["## Landsat（検証用、17山域、10:30）", "", "|指標|V1.2|V1.3|差（95%区間）、上の山域|", "|---|---:|---:|---|"] + [f"|{me}|{g['V1.2'].mean():.4f}|{g['V1.3'].mean():.4f}|{F(res[me])}|" for me, g in E.groupby("metric", sort=False)] + ["", "最もよく合う位置（南北, 東西）：" + "、".join(f"{v} {Y[v].idxmax()}（{Y[v][(0, 0)]:.4f}→{Y[v].max():.4f}）" for v in use), "", f"→ **{'全時刻の計算に進む' if go else 'ここで止める。V1.2を続ける'}**"]
    Path("res").mkdir(exist_ok=True); D.round(4).to_csv("res/cells.csv", index=False); E.round(4).to_csv("res/landsat.csv", index=False); X.round(5).to_csv("res/shift_s2.csv"); Y.round(5).to_csv("res/shift_landsat.csv"); json.dump(dict(delta=best, go=bool(go)), open("res/choice.json", "w")); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


def full(month, delta):
    M, h, T, off = setup(month); y0, y2, yh = cube("p0", month), cube("p2", month), cube("ph", month); o, oh = np.empty_like(y0), np.empty_like(y0); HH = h["h"]
    for i in range(len(T)):
        if not h["ok"][i]: o[i] = y2[i]; oh[i] = y2[i]; continue
        ix, _ = M.index(M.field(HH[i]), off[i], delta); o[i] = M.apply(y0[i], y2[i], ix); oh[i] = M.apply(yh[i], y2[i], ix)
    Path("y").mkdir(exist_ok=True); m = np.load(glob.glob(f"o/**/m_{month}.npz", recursive=True)[0]); np.savez_compressed(f"y/m_{month}.npz", **{k: m[k] for k in m.files})
    for c, k in enumerate(np.array_split(np.arange(o.shape[1]), sv.NCH)): np.savez_compressed(f"y/c{c}_{month}.npz", y=o[:, k], yh=oh[:, k])
    print("OUT", month, len(T), "low %.4f, V1.2 %.4f" % ((o[o < 255] == 1).mean(), (y2[y2 < 255] == 1).mean()))


def stats(k):
    """The V1.1/V1.2 statistics with ready-made classes."""
    from scipy.ndimage import map_coordinates
    q = np.load("p/px.npz"); ix = np.array_split(np.arange(len(q["z"])), sv.NCH)[k]; la, lo = sj.latc(q["i"][ix]), sj.lonc(q["j"][ix]); P = len(ix); F = sorted(glob.glob(f"y/**/c{k}_*.npz", recursive=True), key=lambda f: f[-11:]); assert len(F) == 68; M = [np.load(re.sub(r"c\d+_", "m_", f)) for f in F]; y = np.concatenate([np.load(f)["y"] for f in F])
    t = pd.to_datetime(np.concatenate([m["t"] for m in M]), format="ISO8601"); V = np.concatenate([m["v"] for m in M]); sat = np.concatenate([m["s"] for m in M]); hod = np.asarray(t.hour); j = t + pd.Timedelta(hours=9); mon = np.asarray(j.month); half = np.asarray((j.tz_convert(None) - pd.Timestamp("2020-08-01")).days // 10 % 2).astype(bool)
    def tab(y, f, sel=slice(None)): s = np.zeros(len(t), bool); s[sel] = True; return np.stack([np.stack([f(y[s & (mon == m) & (hod == h)]).sum(0) for h in HO]) for m in range(1, 13)]).astype(np.float32)
    low, val, hid, sno = (lambda x: x == 1), (lambda x: x < 255), (lambda x: x == 2), (lambda x: x == 3)
    def mean(K, Q, ms, hs=(0, 1, 2, 3), need=30): k_, n_ = K[[m - 1 for m in ms]][:, list(hs)].sum(1), Q[[m - 1 for m in ms]][:, list(hs)].sum(1); return np.where((n_ >= need).all(0), (k_ / np.maximum(n_, 1)).mean(0), np.nan)
    K, Q, Hh, Sn = (tab(y, f) for f in (low, val, hid, sno)); o = dict(annual=mean(K, Q, range(1, 13)), MAM=mean(K, Q, (3, 4, 5)), JJA=mean(K, Q, (6, 7, 8)), SON=mean(K, Q, (9, 10, 11)), DJF=mean(K, Q, (12, 1, 2)), warm=mean(K, Q, WARM), warm_corrected=mean(K, Q - Hh, WARM))
    for h, n in enumerate(("0800", "1030", "1200", "1500")): o["warm_" + n] = mean(K, Q, WARM, (h,), 15)
    o["warm_high"] = mean(Hh, Q, WARM); o["t1030_son"] = mean(K, Q, range(6, 12), (1,), 15); o["n_warm"] = Q[4:10].sum((0, 1)); o["snow_months"] = ((Sn.sum(1) / np.maximum(Q.sum(1), 1) > .1) | (Q.sum(1) < 30)).sum(0).astype(np.float32)
    wk, wn = np.zeros((4, P), np.float32), np.zeros((4, P), np.float32); co = [(sj.WLA[0] - la) / .25, (lo - sj.WLO[0]) / .25]
    for i in np.flatnonzero(np.isin(mon, WARM) & np.isfinite(V).all((1, 2, 3))):
        u, v = (map_coordinates(V[i, c], co, order=1) for c in (0, 1)); s = np.where(abs(v) >= abs(u), np.where(v < 0, 0, 2), np.where(u < 0, 1, 3)); s = np.where(np.hypot(u, v) >= 3, s, 9)
        for c in range(4): g = (s == c) & (y[i] < 255); wn[c] += g; wk[c] += g & (y[i] == 1)
    for c, n in enumerate("NESW"): o["wind_" + n] = np.where(wn[c] >= 40, wk[c] / np.maximum(wn[c], 1), np.nan)
    for s, n in ((8, "h8"), (9, "h9")): o[n] = mean(tab(y, low, sat == s), tab(y, val, sat == s), WARM, need=20)
    del y; y = np.concatenate([np.load(f)["yh"] for f in F])
    for g, s in (("A", half), ("B", ~half)): o["half" + g] = mean(tab(y, low, s), tab(y, val, s), WARM, need=15)
    Path("st").mkdir(exist_ok=True); np.savez_compressed(f"st/s_{k}.npz", ix=ix, nt=len(t), **{a_: np.asarray(b, np.float32) for a_, b in o.items()}); print("OUT chunk", k, "times", len(t), {a_: round(float(np.nanmean(b)), 3) for a_, b in o.items()})


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    {"heights": lambda: heights(a[0]), "classify": lambda: classify(a[0], int(a[1])), "dev": lambda: dev(a[0]), "choose": choose, "full": lambda: full(a[0], int(a[1])), "stats": lambda: stats(int(a[0])), "merge": sv.merge}[c]()
