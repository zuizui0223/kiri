"""RealFog Japan v1.2: `base` puts the island-wide correction of Yakushima (docs/REALFOG22_PLAN.md) under the published v1.1 files; `audit` checks the finished set against v1.1 and rc1 (docs/REALFOG23_PLAN.md)."""
import glob, hashlib, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio as rio
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
lo = lambda v: np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4))); si = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
WARM, COLD = np.arange(4, 10), np.r_[0:4, 10:12]


def rd(f):
    with rio.open(f) as s: return s.read(), s.profile.copy(), s.descriptions, s.scales, s.tags(), s.transform


def base():
    """v11true/ (published) -> v11/ (the same names, Yakushima corrected)."""
    P = Path(G1("v11true/**/*_fog_by_hour_may-oct.tif")).parent; O = Path("v11"); O.mkdir(exist_ok=True); [shutil.copy(f, O) for f in P.iterdir() if f.is_file()]; a = np.load(G1("yk/**/arrays.npz")); sh = a["shift"][1]; n = lambda k: f"RealFog_Japan_v1.1_{k}.tif"; A = {k: rd(P / n(k)) for k in ("fog_by_hour_nov-apr", "fog_by_hour_may-oct", "fog_without_rain_by_hour_nov-apr", "fog_without_rain_by_hour_may-oct", "fog_by_month", "fog_without_rain_by_month", "fog", "fog_without_rain")}; r, c = map(np.array, rio.transform.rowcol(A["fog"][5], a["lo"], a["la"])); g = lambda k: A[k][0][:, r, c].astype(float) * 1e-4; assert all((A[k][0][:, r, c] != 65535).all() for k in A); q4 = lambda v: np.round(np.clip(v, 0, 1), 4); H = {}  # noqa: E731
    for h, s in ((0, "nov-apr"), (1, "may-oct")):
        old, dry = g("fog_by_hour_" + s), g("fog_without_rain_by_hour_" + s); assert np.abs(old - a["old"][h]).max() < 2e-4; new = q4(si(lo(old) + sh[h])); H[h] = (old, new); A["fog_by_hour_" + s][0][:, r, c] = np.rint(new * 1e4); A["fog_without_rain_by_hour_" + s][0][:, r, c] = np.rint(np.minimum(new, q4(dry * np.divide(new, old, out=np.ones_like(old), where=old > 0))) * 1e4)
    m, d = g("fog_by_month"), g("fog_without_rain_by_month"); nm = m.copy()
    for h, ix in ((1, WARM), (0, COLD)): nm[ix] = si(lo(m[ix]) + (lo(H[h][1].mean(0)) - lo(H[h][0].mean(0))))
    nm = q4(nm); nd = np.minimum(nm, q4(d * np.divide(nm, m, out=np.ones_like(m), where=m > 0))); A["fog_by_month"][0][:, r, c] = np.rint(nm * 1e4); A["fog_without_rain_by_month"][0][:, r, c] = np.rint(nd * 1e4)
    for k, v in (("fog", nm), ("fog_without_rain", nd)): A[k][0][:, r, c] = np.rint(q4(np.stack([v[WARM].mean(0), v[COLD].mean(0), v.mean(0)])) * 1e4)
    if "pieces" in sys.argv: pieces(A)
    for k, (x, pr, de, sc, tg, _) in A.items():
        with rio.open(O / n(k), "w", **pr) as f:
            f.write(x); f.scales = sc; f.update_tags(**tg)
            for i, t in enumerate(de, 1):
                if t: f.set_band_description(i, t)
    print("OUT Yakushima pixels", len(r), "year mean", (100 * g("fog")[2].mean()).round(1), "from", round(float(100 * m.mean()), 1), "| largest change in points", round(float(100 * np.abs(H[1][1] - H[1][0]).max()), 1)); np.savez_compressed("yk/rc.npz", r=r, c=c)


def pieces(A):
    """One more piece of the puzzle (docs/REALFOG26_PLAN.md): Aso half way to the new formula at 9, 12 and 15 h. The high mountains of central Honshu are left as in v1.1 (docs/REALFOG27_RESULTS.md)."""
    G = pd.read_pickle(G1("land/**/jp.pkl")); G = G[G.z >= 600].reset_index(drop=True); i, j, la, ln, z = G.i.to_numpy().astype(int), G.j.to_numpy().astype(int), G.la.to_numpy(), G.lo.to_numpy(), G.z.to_numpy(float); q4 = lambda v: np.round(np.clip(v, 0, 1), 4); up = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1); W = up(z, 1500, 1700) * up(ln, 136.99, 137.01) * up(la, 35.19, 35.21) * (1 - up(la, 38.49, 38.51)); q = np.load(G1("k21o/**/improved.npz")); from scipy.spatial import cKDTree; d, k = cKDTree(np.c_[q["la"], q["lo"]]).query(np.c_[la, ln]); km = np.hypot((la - 32.885) * 111.2, (ln - 131.09) * 93.4); V = np.where(d < 1e-4, 1 - up(km, 15, 20), 0); sh = {0: np.zeros((8, len(z))), 1: np.zeros((8, len(z)))}  # noqa: E731
    for h in (0, 1): sh[h][3:6] += .5 * V * np.nan_to_num(q["shift"][2, h][:, k])
    W = 0 * W; sh[1] += -.50 * W;   # the piece of the high mountains of central Honshu was removed after the independent check at Tateyama (docs/REALFOG27_RESULTS.md)
    g = lambda t: A[t][0][:, i, j].astype(float) * 1e-4; dl = {}; ch = (V > 0) | (W > 0); M, D = g("fog_by_month"), g("fog_without_rain_by_month")  # noqa: E731
    for h, s in ((0, "nov-apr"), (1, "may-oct")):
        old, dry = g("fog_by_hour_" + s), g("fog_without_rain_by_hour_" + s); new = np.where(sh[h] == 0, old, q4(si(lo(old) + sh[h]))); dl[h] = lo(new.mean(0)) - lo(old.mean(0)); A["fog_by_hour_" + s][0][:, i, j] = np.rint(new * 1e4); A["fog_without_rain_by_hour_" + s][0][:, i, j] = np.rint(np.where(sh[h] == 0, dry, np.minimum(new, q4(dry * np.divide(new, old, out=np.ones_like(old), where=old > 0)))) * 1e4)
    N = M.copy()
    for h, ix in ((1, WARM), (0, COLD)): N[ix] = np.where(dl[h] == 0, M[ix], q4(si(lo(M[ix]) + dl[h])))
    E = np.where(N == M, D, np.minimum(N, q4(D * np.divide(N, M, out=np.ones_like(M), where=M > 0))))
    for t, v in (("fog_by_month", N), ("fog_without_rain_by_month", E)): A[t][0][:, i, j] = np.rint(v * 1e4)
    for t, v in (("fog", N), ("fog_without_rain", E)):
        x = g(t); y = q4(np.stack([v[WARM].mean(0), v[COLD].mean(0), v.mean(0)])); A[t][0][:, i, j] = np.rint(np.where(ch, y, x) * 1e4)
    np.savez_compressed("yk/pieces.npz", i=i, j=j, aso=V, high=W); print("OUT pieces: Aso pixels", int((V > 0).sum()), "high mountains of central Honshu", int((W > 0).sum()), "| May-Oct mean there, before and after: %.1f %.1f" % (100 * M[WARM][:, z >= 1700].mean(), 100 * N[WARM][:, z >= 1700].mean()), "| Aso %.1f %.1f" % (100 * M[:, V >= 1].mean(), 100 * N[:, V >= 1].mean()))


def audit2():
    """Q1-Q3: the new assembly against v1.1 and the former candidate, with the same ten slopes; then the finished folder."""
    a, b, d = (pd.read_csv(f"{k}/scores.csv").set_index(["mode", "site"]) for k in ("rcA", "rcB", "rc12")); T = pd.DataFrame({"v1.1": a.base, "photographs only": a.rc, "former candidate": b.rc, "v1.2": d.rc}).loc[["year", "camera"]]; print(T.round(2).to_string()); m = T.groupby(level=0).mean(); print("OUT means", m.round(2).to_dict("index")); ky = ["Yakushima", "Aso", "Kirishima", "Kuju"]; print("OUT Kyushu, year left out", T.loc["year"].loc[ky].mean().round(2).to_dict(), "camera left out", T.loc["camera"].loc[ky].mean().round(2).to_dict()); print("OUT Q1", bool(m.loc["year", "v1.2"] <= m.loc["year", "former candidate"] + .005), "Q2", bool(m.loc["camera", "v1.2"] < m.loc["camera", "former candidate"])); T.reset_index().to_csv("scores_all.csv", index=False)
    P, R, O = Path(G1("v11true/**/*_fog_by_hour_may-oct.tif")).parent, Path("rc12"), Path("v12"); O.mkdir(exist_ok=True); N, bad = {}, 0
    for f in sorted(R.glob("RealFog_Japan_v1.2-rc1_*.tif")):
        k = f.stem.replace("RealFog_Japan_v1.2-rc1_", ""); x, pr, de, sc, tg, tr = rd(f); N[k] = x; tg = {u: w for u, w in tg.items() if u != "AREA_OR_POINT"}; tg.update(status="candidate", basis="RealFog Japan v1.1 corrected mountain by mountain; see README and the method layer")
        with rio.open(O / f"RealFog_Japan_v1.2_{k}.tif", "w", **{**pr, "tiled": True}) as g:
            g.write(x); g.scales = sc; g.update_tags(**tg)
            for i, t in enumerate(de, 1):
                if t: g.set_band_description(i, t)
        if k != "photo_weight": t0 = rd(P / f"RealFog_Japan_v1.1_{k}.tif")[0]; nd = 0 if k == "flag" else 65535; same = np.array_equal(x == nd, t0 == nd); bad += not same; print("OUT", k, "missing the same", same, "pixels changed", int((x != t0).any(0).sum()), "largest change %.1f points" % (np.abs(x.astype(int) - t0.astype(int)).max() / 100))
    dry = all((np.where(N[k.replace("fog", "fog_without_rain", 1)] == 65535, 0, N[k.replace("fog", "fog_without_rain", 1)]) <= N[k]).all() for k in ("fog", "fog_by_month", "fog_by_hour_may-oct", "fog_by_hour_nov-apr")); mk = N["fog"][0] != 65535; m = N["fog_by_month"][:, mk] * 1e-4; t = N["fog"][:, mk] * 1e-4; con = max(float(np.abs(t[0] - m[WARM].mean(0)).max()), float(np.abs(t[1] - m[COLD].mean(0)).max()), float(np.abs(t[2] - m.mean(0)).max())); q = np.load("yk/rc.npz"); yk, aso, hi = (np.zeros(mk.shape, bool) for _ in range(3)); yk[q["r"], q["c"]] = True; p = np.load("yk/pieces.npz"); aso[p["i"], p["j"]] = p["aso"] > 0; hi[p["i"], p["j"]] = p["high"] > 0; w = N["photo_weight"]; ph = ((w != 65535) & (w > 0)).any(0) & mk; v0 = [rd(P / f"RealFog_Japan_v1.1_{k}.tif")[0] for k in ("fog_by_hour_may-oct", "fog_by_hour_nov-apr", "fog_by_month")]; ch = np.any([(N[k] != x).any(0) for k, x in zip(("fog_by_hour_may-oct", "fog_by_hour_nov-apr", "fog_by_month"), v0)], 0); out = int((ch & ~(yk | ph | aso | hi)).sum()); M = np.zeros(mk.shape, np.uint8); M[mk] = 1; M[ph] = 2
    for z_, code in ((yk, 3), (hi, 5), (aso, 7)): M[z_ & mk] = code; M[z_ & ph] = code + 1
    print("OUT rain-free <= all fog", bool(dry), "| season and year against months %.5f" % con, "| changed", int(ch.sum()), "elsewhere", out, "of", int(mk.sum()), "| by method", {int(k): int((M == k).sum()) for k in np.unique(M) if k}); f0 = rio.open(P / "RealFog_Japan_v1.1_flag.tif")
    with rio.open(O / "RealFog_Japan_v1.2_method.tif", "w", **f0.profile) as g: g.write(M, 1); g.set_band_description(1, "1 as v1.1, 2 photographs, 3 Yakushima, 7 Aso; +1 with photographs (4, 8)")
    st = pd.concat([pd.read_pickle(G1("p6/**/st.pkl")), pd.read_pickle(G1("p5/**/st.pkl"))]).drop_duplicates("s"); st = st[(st.CTRY == "JA") & (st.e >= 600)]; ob = pd.concat([pd.read_pickle(G1("t5/**/new.pkl"))[["s", "t", "any"]], pd.read_pickle(G1("f6/**/any_pred.pkl"))[["s", "t", "any"]]]).drop_duplicates(["s", "t"]).reset_index(drop=True); ob["m"] = (ob.t + pd.Timedelta("9h")).dt.month; G = pd.read_pickle(G1("land/**/jp.pkl")); G = G[G.z >= 600]; worse = 0
    for s in st.itertuples():
        d_ = np.hypot((G.la - s.lat) * 111.2, (G.lo - s.lon) * 91); k = np.flatnonzero(d_ <= 2.5); o = ob[ob.s == s.s].groupby("m")["any"].mean()
        if not len(k) or len(o) < 12: continue
        k = k[np.argmin(abs(G.z.to_numpy()[k] - s.e) + 60 * d_.to_numpy()[k])]; i, j = int(G.i.iloc[k]), int(G.j.iloc[k]); x, y = v0[2][:, i, j] / 100, N["fog_by_month"][:, i, j] / 100; e0, e1 = abs(x.mean() - 100 * o.mean()), abs(y.mean() - 100 * o.mean()); worse += e1 > e0 + .5; print("OUT station", s.name, "observed %.1f v1.1 %.1f v1.2 %.1f" % (100 * o.mean(), x.mean(), y.mean()), "changed" if (x != y).any() else "")
    print("OUT Q3", bool(not bad and dry and con < 2e-4 and out == 0 and not worse)); shutil.copy(R / "validation.csv", O / "validation_photographs.csv"); shutil.copy("scores_all.csv", O / "scores_photographs.csv"); [shutil.copy(f, O) for f in P.glob("*ATTRIBUTION*")]; GA = pd.read_pickle(G1("land/**/jp.pkl")); z = np.full(mk.shape, np.nan); z[GA.i.astype(int), GA.j.astype(int)] = GA.z; F0, F1 = rd(P / "RealFog_Japan_v1.1_fog.tif")[0] / 100, N["fog"] / 100; rows = []
    for nm, mask, bands in (("Yakushima", yk, (600, 900, 1200, 1500, 2000)), ("high Honshu", hi, (1500, 1700, 2000, 2500, 3000, 3800)), ("Aso", aso, (600, 900, 1200, 1600))):
        if not mask.any(): continue
        for a_, b_ in zip(bands[:-1], bands[1:]): u = mask & (z >= a_) & (z < b_); rows.append(dict(piece=nm, band=f"{a_}-{b_}", n=int(u.sum()), warm_old=F0[0][u].mean(), warm_new=F1[0][u].mean(), cold_old=F0[1][u].mean(), cold_new=F1[1][u].mean(), year_old=F0[2][u].mean(), year_new=F1[2][u].mean()))
    print("OUT by piece and elevation (%)"); print(pd.DataFrame(rows).round(1).to_string(index=False)); figure(F0, F1, M, f0.transform, O)


def figure(F0, F1, M, tr, O):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm; from matplotlib.colors import ListedColormap
    for f in fm.findSystemFonts():
        if "NotoSansCJK-Regular" in f: fm.fontManager.addfont(f)
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]; fig, ax = plt.subplots(2, 3, figsize=(12.6, 9.2), constrained_layout=True); nan = lambda v: np.where(v > 600, np.nan, v)  # noqa: E731
    for row, (w, e, s, n, t) in zip(ax, ((130.05, 131.75, 30.15, 33.45, "九州"), (136.9, 139.6, 35.9, 37.1, "本州中部"))):
        i0, i1, j0, j1 = [int(round(v)) for v in ((n - tr.f) / tr.e, (s - tr.f) / tr.e, (w - tr.c) / tr.a, (e - tr.c) / tr.a)]; kw = dict(extent=(w, e, s, n), interpolation="nearest", aspect=1 / np.cos(np.radians((s + n) / 2))); a, b = nan(F0[0][i0:i1, j0:j1]), nan(F1[0][i0:i1, j0:j1]); q = row[0].imshow(b, cmap="viridis", vmin=0, vmax=60, **kw); row[0].set_title(f"{t}：v1.2 の霧（5〜10月）", loc="left", fontsize=11); fig.colorbar(q, ax=row[0], shrink=.7, pad=.01).set_label("%", fontsize=9); q = row[1].imshow(b - a, cmap="RdBu_r", vmin=-20, vmax=20, **kw); row[1].set_title("v1.1 との差", loc="left", fontsize=11); fig.colorbar(q, ax=row[1], shrink=.7, pad=.01).set_label("ポイント", fontsize=9); m = M[i0:i1, j0:j1].astype(float); m = np.select([m == 0, m == 1, np.isin(m, (3, 4)), np.isin(m, (5, 6)), np.isin(m, (7, 8))], [np.nan, 0, 1, 2, 3], 4); m = np.where(np.isin(M[i0:i1, j0:j1], (2, 4, 6, 8)), 4, m); row[2].imshow(m, cmap=ListedColormap(["#d4d4cf", "#2a78d6", "#eda100", "#1baf7a", "#e34948"]), vmin=-.5, vmax=4.5, **kw); row[2].set_title("どのピースを使ったか", loc="left", fontsize=11)
        for x in row: x.tick_params(labelsize=8)
    from matplotlib.patches import Patch; ax[1, 2].legend(handles=[Patch(color=c_, label=l) for c_, l in (("#d4d4cf", "v1.1のまま"), ("#2a78d6", "屋久島の式"), ("#1baf7a", "阿蘇（真ん中）"), ("#e34948", "写真に合わせた"))], fontsize=8, loc="upper left"); fig.suptitle("山ごとに組み立てた霧の地図（標高600 m以上、RealFog Japan v1.2 候補）", x=.01, ha="left", fontsize=13); fig.savefig(O / "pieces_v1.2.png", dpi=110)


def yakufig():
    """Yakushima in v1.1 and v1.2, year mean."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
    for f in fm.findSystemFonts():
        if "NotoSansCJK-Regular" in f: fm.fontManager.addfont(f)
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]; q = np.load("yk/rc.npz"); r, c = q["r"], q["c"]; a, *_, tr = rd(G1("v11true/**/RealFog_Japan_v1.1_fog.tif")); b = rd("v12/RealFog_Japan_v1.2_fog.tif")[0]; r0, r1, c0, c1 = r.min() - 2, r.max() + 3, c.min() - 2, c.max() + 3; kw = dict(extent=(tr.c + tr.a * c0, tr.c + tr.a * c1, tr.f + tr.e * r1, tr.f + tr.e * r0), interpolation="nearest", aspect=1.16); im = lambda v: np.where(v[r0:r1, c0:c1] == 65535, np.nan, v[r0:r1, c0:c1] / 100); A, B = im(a[2].astype(float)), im(b[2].astype(float)); fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.4), constrained_layout=True)  # noqa: E731
    for x, v, t in ((ax[0], A, "v1.1（これまで）"), (ax[1], B, "v1.2（今回）")): h = x.imshow(v, cmap="viridis", vmin=0, vmax=60, **kw); x.set_title(t, loc="left", fontsize=12)
    fig.colorbar(h, ax=ax[:2], shrink=.8, pad=.01).set_label("霧の中にある時間の割合（%、1年平均）", fontsize=9); h = ax[2].imshow(B - A, cmap="RdBu_r", vmin=-25, vmax=25, **kw); ax[2].set_title("差（v1.2 − v1.1）", loc="left", fontsize=12); fig.colorbar(h, ax=ax[2], shrink=.8, pad=.01).set_label("ポイント", fontsize=9); fig.suptitle("屋久島の霧（標高600 m以上、1991〜2020年、視程1 km未満）", x=.01, ha="left", fontsize=13); fig.savefig("v12/yakushima_v1.1_v1.2.png", dpi=130)


def audit():
    """P1-P4, and the finished folder."""
    P, B, R, O = Path(G1("v11true/**/*_fog_by_hour_may-oct.tif")).parent, Path("v11"), Path("rc12"), Path("v12"); O.mkdir(exist_ok=True); S = pd.read_csv(R / "scores.csv"); old = pd.read_csv("docs/rf12rc1/scores.csv"); x = S.merge(old, on=["site", "mode"], suffixes=("", "_rc1")); y = x[x["mode"] == "year"].set_index("site"); c = x[x["mode"] == "camera"].set_index("site"); print(x[["site", "mode", "base_rc1", "rc_rc1", "base", "rc"]].rename(columns=dict(base_rc1="v1.1", rc_rc1="rc1", base="yakushima base", rc="v1.2")).round(2).to_string(index=False)); ky = ["Yakushima", "Aso", "Kirishima", "Kuju"]; print("OUT year left out, eight slopes: v1.1 %.2f rc1 %.2f v1.2 %.2f | Kyushu %.2f %.2f %.2f" % (y.base_rc1.mean(), y.rc_rc1.mean(), y.rc.mean(), y.base_rc1[ky].mean(), y.rc_rc1[ky].mean(), y.rc[ky].mean())); print("OUT camera left out, eight slopes: v1.1 %.2f rc1 %.2f v1.2 %.2f | Yakushima %.2f %.2f %.2f" % (c.base_rc1.mean(), c.rc_rc1.mean(), c.rc.mean(), c.base_rc1["Yakushima"], c.rc_rc1["Yakushima"], c.rc["Yakushima"])); p1 = y.rc.mean() <= min(y.base_rc1.mean(), y.rc_rc1.mean()); p2 = c.rc["Yakushima"] <= c.base_rc1["Yakushima"] / 2; oth = x[x.site != "Yakushima"]; p3 = float((oth.rc - oth.rc_rc1).abs().max()) <= .01; print("OUT P1", bool(p1), "P2", bool(p2), "P3", bool(p3), "largest difference elsewhere", float((oth.rc - oth.rc_rc1).abs().max()))
    V = pd.read_csv(R / "validation.csv"); v = V[(V["mode"] == "year") & (V.site == "Yakushima")]; print("OUT Yakushima, year left out, by half-year and hour (%): seen, base, final"); print((100 * v.groupby(["warm", "hr"])[["seen", "base", "rc"]].mean()).round(1).to_string())
    N = {}; bad = 0
    for f in sorted(R.glob("RealFog_Japan_v1.2-rc1_*.tif")):
        k = f.stem.replace("RealFog_Japan_v1.2-rc1_", ""); a, pr, de, sc, tg, tr = rd(f); N[k] = a; tg = {u: w for u, w in tg.items() if u != "AREA_OR_POINT"}; tg.update(status="candidate", basis="RealFog Japan v1.1, Yakushima corrected with the upper air of JMA MSM and Himawari-9, eight slopes fitted to photographs")
        with rio.open(O / f"RealFog_Japan_v1.2_{k}.tif", "w", **{**pr, "tiled": True}) as g:
            g.write(a); g.scales = sc; g.update_tags(**tg)
            for i, t in enumerate(de, 1):
                if t: g.set_band_description(i, t)
        if k not in ("photo_weight",): t0 = rd(P / f"RealFog_Japan_v1.1_{k}.tif")[0]; nd = 0 if k == "flag" else 65535; same = np.array_equal(a == nd, t0 == nd); bad += not same; ch = (a != t0).any(0); print("OUT", k, "bands", len(a), "missing the same", same, "pixels changed", int(ch.sum()), "largest change %.2f points" % (np.abs(a.astype(int) - t0.astype(int)).max() / 100))
    dry = all((np.where(N[k.replace("fog", "fog_without_rain", 1)] == 65535, 0, N[k.replace("fog", "fog_without_rain", 1)]) <= N[k]).all() for k in ("fog", "fog_by_month", "fog_by_hour_may-oct", "fog_by_hour_nov-apr")); mk = N["fog"][0] != 65535; m = N["fog_by_month"][:, mk] * 1e-4; t = N["fog"][:, mk] * 1e-4; con = max(float(np.abs(t[0] - m[WARM].mean(0)).max()), float(np.abs(t[1] - m[COLD].mean(0)).max()), float(np.abs(t[2] - m.mean(0)).max())); rc = np.load("yk/rc.npz"); yk = np.zeros(mk.shape, bool); yk[rc["r"], rc["c"]] = True; w = N["photo_weight"]; ph = ((w != 65535) & (w > 0)).any(0) & mk; v0 = [rd(P / f"RealFog_Japan_v1.1_{k}.tif")[0] for k in ("fog_by_hour_may-oct", "fog_by_hour_nov-apr", "fog_by_month")]; ch = np.any([(N[k] != a).any(0) for k, a in zip(("fog_by_hour_may-oct", "fog_by_hour_nov-apr", "fog_by_month"), v0)], 0); out = int((ch & ~(yk | ph)).sum()); print("OUT rain-free <= all fog", bool(dry), "| season and year against months, largest %.5f" % con, "| pixels: Yakushima", int(yk.sum()), "photographs", int(ph.sum()), "both", int((yk & ph).sum()), "changed", int(ch.sum()), "changed elsewhere", out, "of", int(mk.sum())); M = np.zeros(mk.shape, np.uint8); M[mk] = 1; M[ph] = 2; M[yk] = 3; M[yk & ph] = 4; f0 = rio.open(P / "RealFog_Japan_v1.1_flag.tif"); pr = f0.profile.copy()
    with rio.open(O / "RealFog_Japan_v1.2_method.tif", "w", **pr) as g: g.write(M, 1); g.set_band_description(1, "1 as v1.1, 2 fitted to photographs, 3 Yakushima, 4 Yakushima fitted to photographs")
    st = pd.concat([pd.read_pickle(G1("p6/**/st.pkl")), pd.read_pickle(G1("p5/**/st.pkl"))]).drop_duplicates("s"); st = st[(st.CTRY == "JA") & (st.e >= 600)] if "CTRY" in st else st; ob = pd.concat([pd.read_pickle(G1("t5/**/new.pkl"))[["s", "t", "any"]], pd.read_pickle(G1("f6/**/any_pred.pkl"))[["s", "t", "any"]]]).drop_duplicates(["s", "t"]).reset_index(drop=True); ob["m"] = (ob.t + pd.Timedelta("9h")).dt.month; G = pd.read_pickle(G1("land/**/jp.pkl")); G = G[G.z >= 600]; bad_s = 0
    for s in st.itertuples():
        d = np.hypot((G.la - s.lat) * 111.2, (G.lo - s.lon) * 91); k = np.flatnonzero(d <= 2.5)
        if not len(k): continue
        k = k[np.argmin(abs(G.z.to_numpy()[k] - s.e) + 60 * d.to_numpy()[k])]; i, j = int(G.i.iloc[k]), int(G.j.iloc[k]); o = ob[ob.s == s.s].groupby("m")["any"].mean(); a, b = v0[2][:, i, j] / 100, N["fog_by_month"][:, i, j] / 100
        if len(o) == 12: e0, e1 = abs(a.mean() - 100 * o.mean()), abs(b.mean() - 100 * o.mean()); bad_s += e1 > e0 + .5; print("OUT station", s.name, "%.0f m" % s.e, "observed %.1f v1.1 %.1f v1.2 %.1f" % (100 * o.mean(), a.mean(), b.mean()))
    p4 = not bad and dry and con < 2e-4 and out == 0 and not bad_s; print("OUT P4", bool(p4)); r, c = np.nonzero(yk); z = np.full(mk.shape, np.nan); GA = pd.read_pickle(G1("land/**/jp.pkl")); z[GA.i.astype(int), GA.j.astype(int)] = GA.z; zz = z[yk]; F0 = rd(P / "RealFog_Japan_v1.1_fog.tif")[0][:, yk] / 100; F1 = N["fog"][:, yk] / 100; D0, D1 = rd(P / "RealFog_Japan_v1.1_fog_without_rain.tif")[0][:, yk] / 100, N["fog_without_rain"][:, yk] / 100; b = pd.cut(zz, [599, 900, 1200, 1500, 2000], labels=["600-900", "900-1200", "1200-1500", "1500-"]); T = pd.DataFrame(dict(b=b, w0=F0[0], w1=F1[0], c0=F0[1], c1=F1[1], y0=F0[2], y1=F1[2], d0=D0[2], d1=D1[2])); print("OUT Yakushima by elevation: May-Oct, Nov-Apr, year, rain-free year (v1.1, v1.2)"); print(T.groupby("b", observed=True).mean().round(1).assign(n=T.groupby("b", observed=True).size()).to_string()); shutil.copy(R / "validation.csv", O / "validation_photographs.csv"); x.to_csv(O / "scores_photographs.csv", index=False); [shutil.copy(f, O) for f in P.glob("*ATTRIBUTION*")]
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
    for f in fm.findSystemFonts():
        if "NotoSansCJK-Regular" in f: fm.fontManager.addfont(f)
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]; tr = f0.transform; r0, r1, c0, c1 = r.min() - 2, r.max() + 3, c.min() - 2, c.max() + 3; ext = (tr.c + tr.a * c0, tr.c + tr.a * c1, tr.f + tr.e * r1, tr.f + tr.e * r0); fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.4), constrained_layout=True)
    def im(v): o = np.full((r1 - r0, c1 - c0), np.nan); o[r - r0, c - c0] = v; return o
    kw = dict(extent=ext, interpolation="nearest", aspect=1.16)
    for a, v, t in ((ax[0], F0[2], "v1.1（これまで）"), (ax[1], F1[2], "v1.2（今回）")): q = a.imshow(im(v), cmap="viridis", vmin=0, vmax=60, **kw); a.set_title(t, loc="left", fontsize=12)
    cb = fig.colorbar(q, ax=ax[:2], shrink=.8, pad=.01); cb.set_label("霧の中にある時間の割合（%、1年平均）", fontsize=9); q = ax[2].imshow(im(F1[2] - F0[2]), cmap="RdBu_r", vmin=-25, vmax=25, **kw); ax[2].set_title("差（v1.2 − v1.1）", loc="left", fontsize=12); cb = fig.colorbar(q, ax=ax[2], shrink=.8, pad=.01); cb.set_label("ポイント", fontsize=9)
    for a in ax: a.tick_params(labelsize=8)
    fig.suptitle("屋久島の霧（標高600 m以上、1991〜2020年、視程1 km未満）", x=.01, ha="left", fontsize=13); fig.savefig(O / "yakushima_v1.1_v1.2.png", dpi=130)


if __name__ == "__main__": globals()[sys.argv[1]]()
