"""Where the error of the maps comes from in Kyushu compared with the rest of Japan (description only, docs/KYUSHU_ERROR.md). Aggregates only."""
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fine100 as f, modis250 as md, openland as ol
KY = ("yakushima", "kyushu", "sobo", "kirishima", "hikosan", "kuju", "amami"); BD = (("500 mの中", lambda x, m: x - f.box(x, m, (5, 5))), ("500 m〜2.5 km", lambda x, m: f.box(x, m, (5, 5)) - f.box(x, m)), ("2.5〜10 km", lambda x, m: f.box(x, m) - f.box(x, m, (101, 101))))


def stats(x, L, a, b, m, dv):
    X, T, A, B = (dv(np.where(m, v, 0), m) for v in (x, L, a, b)); o = m & np.isfinite(X + T + A + B)
    if o.sum() < 5000: return None
    X, T, A, B = (v[o] - v[o].mean() for v in (X, T, A, B)); sig = max((A * B).mean(), 1e-9); rel = sig / np.sqrt((A * A).mean() * (B * B).mean()); rel = 2 * rel / (1 + rel); r = (X * T).mean() / np.sqrt((X * X).mean() * (T * T).mean()); return dict(n=int(o.sum()), r=r, rel=rel, rc=r / np.sqrt(max(rel, 1e-3)), slope=(X * T).mean() / (X * X).mean(), sd_map=100 * X.std(), sd_true=100 * np.sqrt(sig))


def spatial():
    import modis250_pm as pm
    f.RG.update(md.AR); R = []
    for sub, keys in (("m1", list(md.A13) + list(md.A16)), ("m2", list(md.H14))):
        if os.path.islink("m"): os.unlink("m")
        os.symlink(sub, "m")
        for key in keys:
            g = dict(np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0])); O = dict(np.load(glob.glob(f"l/**/l_{key}.npz", recursive=True)[0])); base = (g["tree"] >= .8) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & (g["t_z"] > 100); V, _ = pm.viirs(key); p5, x1, x2 = ol.get("z15/kiri_slope_cloud_500m.tif", "warm_1030", key), ol.get("z15/kiri_slope_cloud_100m.tif", 1, key), ol.get("z15/kiri_slope_cloud_250m_early_afternoon.tif", 1, key); p3 = (ol.get("z15/kiri_slope_cloud_500m.tif", "warm_1200", key) + ol.get("z15/kiri_slope_cloud_500m.tif", "warm_1500", key)) / 2
            for nm, x, ref, (L, a, b) in (("100 m版 10:30", x1, "Landsat（kiriの規則）", (g["ls"], g["ls_a"], g["ls_b"])), ("100 m版 10:30", x1, "Landsat（CFMask）", (O["l8q"], O["l8q_a"], O["l8q_b"])), ("500 m版 10:30", p5, "Landsat（kiriの規則）", (g["ls"], g["ls_a"], g["ls_b"])), ("250 m版 昼すぎ", x2, "VIIRS", V), ("500 m版 12・15時", p3, "VIIRS", V)):
                m = base & np.isfinite(x + L + a + b)
                for band, dv in BD:
                    if m.sum() < 5000: continue
                    s = stats(x, L, a, b, m, dv)
                    if s: R.append(dict(region=key, kyushu=key in KY, map=nm, ref=ref, band=band, **s))
            print("OUT", key, flush=True)
    return pd.DataFrame(R)


def stations():
    import synop_score as ss
    A = ss.coded("o/**/o_*.pkl"); H = ss.coded("o/**/hill.pkl"); D = pd.concat([A[A.h.isin([9, 12, 15])], H[H.h.isin([9, 12, 15])]], ignore_index=True).drop_duplicates(["STATION", "t"]); a = D.groupby(["STATION", "m", "h"]).L.agg(["size", "mean"]).reset_index(); a = a[a["size"] >= 30]; w = a.pivot_table(index="STATION", columns="h", values="mean"); c = a.groupby(["STATION", "h"]).size().unstack(); ok = (c[9] == 6) & (c[15] == 6); T = w[[9, 15]].mean(axis=1)[ok]; co = D.groupby("STATION").agg(lat=("LATITUDE", lambda v: float(pd.to_numeric(v).median())), lon=("LONGITUDE", lambda v: float(pd.to_numeric(v).median())), z=("ELEVATION", lambda v: float(pd.to_numeric(v).median()))); s = co.join(T.rename("T"), how="inner").reset_index(); s = ss.sample(s); s = s[s.warm.notna()].copy(); s["est"] = np.clip(s.warm + s.warm_high * (.570 + .107 * np.clip(s.z / 1000, 0, 2)), 0, 1); s["e"] = 100 * (s.est - s["T"]); s["pi"] = (s["T"] - s.warm) / s.warm_high; s["ky"] = s.lat.between(30, 34) & s.lon.between(129, 132.2); s["isl"] = s.lat < 30
    return s, a


def main():
    R = spatial(); Path("res").mkdir(exist_ok=True); R.round(4).to_csv("res/areas.csv", index=False); o = ["# 九州の誤差はどこから来るか（記述）", "", "九州7山域（屋久島、九州山地、大崩・祖母、霧島、英彦山、九重・阿蘇、奄美大島）と、ほかの36山域の平均。森林の画素。雑音補正は、正解の日付の2分割（奇数年・偶数年）から。傾きは、地図の差1に対する正解の差（1より大きければ、地図は差を小さく見せている）。", "", "|地図|正解|細かさ|雑音補正の相関：九州|ほか|傾き：九州|ほか|地図の差のSD：九州|正解の本当の差のSD：九州|", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for (m, r, b), d in R.groupby(["map", "ref", "band"], sort=False): k, n = d[d.kyushu], d[~d.kyushu]; pool = lambda x: np.average(x.r / np.sqrt(x.rel.clip(lower=1e-3)), weights=x.rel); o.append(f"|{m}|{r}|{b}|{pool(k):.2f}|{pool(n):.2f}|{k.slope.mean():.2f}|{n.slope.mean():.2f}|{k.sd_map.mean():.2f}|{k.sd_true.mean():.2f}|")  # noqa: E731
    o += ["", "## 九州の山域ごと（100 m版とLandsat（kiriの規則）、250 m版とVIIRS。雑音補正の相関／傾き）", "", "|山域|" + "|".join(f"{m[:6]} {b}" for m in ("100 m版", "250 m版") for b, _ in BD) + "|", "|---|" + "---:|" * 6]
    for k in KY: o.append(f"|{md.AR[k][0]}|" + "|".join((lambda d: f"{d.rc.iloc[0]:.2f}／{d.slope.iloc[0]:.2f}" if len(d) else "—")(R[(R.region == k) & R["map"].str.startswith(m) & (R.ref != "Landsat（CFMask）") & (R.band == b)]) for m in ("100 m版", "250 m版") for b, _ in BD) + "|")
    s, a = stations(); g = lambda d: f"{len(d)}|{d.e.mean():+.1f}|{d.e.abs().mean():.1f}|{d.e.std():.1f}|{d.pi.mean():.2f}|{100 * d['T'].mean():.0f}|{100 * d.warm_high.mean():.0f}|"  # noqa: E731
    o += ["", "## 総量の推定：目視の下層雲量との差（9時と15時の平均、5〜10月、ポイント）", "", "|地域|地点|ずれ|誤差の平均|地点間のSD|逆算したπ|目視の量（%）|隠れた割合（%）|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for n, d in (("九州（北緯30〜34度）低地", s[s.ky & (s.z < 400)]), ("九州の山（400 m以上）", s[s.ky & (s.z >= 400)]), ("南西諸島", s[s.isl]), ("ほかの地域の低地", s[~s.ky & ~s.isl & (s.z < 400)]), ("ほかの地域の山", s[~s.ky & ~s.isl & (s.z >= 400)])):
        if len(d): o.append(f"|{n}|{g(d)}")
    b = a.merge(s[["STATION", "ky", "isl", "z"]], on="STATION"); b = b[~b.isl & b.h.isin([9, 15])]; o += ["", "月ごとの目視の下層雲量（%、9・15時）：", "", "|地域|5月|6月|7月|8月|9月|10月|", "|---|" + "---:|" * 6]
    for n, d in (("九州の低地", b[b.ky & (b.z < 400)]), ("九州の山", b[b.ky & (b.z >= 400)]), ("ほかの低地", b[~b.ky & (b.z < 400)]), ("ほかの山", b[~b.ky & (b.z >= 400)])): v = 100 * d.groupby("m")["mean"].mean(); o.append(f"|{n}|" + "|".join(f"{v.get(i, np.nan):.0f}" for i in range(5, 11)) + "|")
    Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


if __name__ == "__main__": main()
