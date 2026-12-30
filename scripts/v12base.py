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
    for k, (x, pr, de, sc, tg, _) in A.items():
        with rio.open(O / n(k), "w", **pr) as f:
            f.write(x); f.scales = sc; f.update_tags(**tg)
            for i, t in enumerate(de, 1):
                if t: f.set_band_description(i, t)
    print("OUT Yakushima pixels", len(r), "year mean", (100 * g("fog")[2].mean()).round(1), "from", round(float(100 * m.mean()), 1), "| largest change in points", round(float(100 * np.abs(H[1][1] - H[1][0]).max()), 1)); np.savez_compressed("yk/rc.npz", r=r, c=c)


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
