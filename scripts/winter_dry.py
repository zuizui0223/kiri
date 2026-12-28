"""Winter (November-April) dryness of the air at JMA humidity stations against the winter cloud maps (docs/WINTERFINE_PLAN.md, B). fetch | score. Station values stay out of Git."""
import glob, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dryday as dd, sunshine as su
MO = [(y, m) for y in (2023, 2024, 2025, 2026) for m in (1, 2, 3, 4, 11, 12) if (2023, 11) <= (y, m) <= (2026, 11)]; MS = (11, 12, 1, 2, 3, 4)


def fetch():
    """One connection, 12 s between requests; stations of Kyushu and all stations at 400 m or higher that measure humidity."""
    import requests
    S = requests.Session(); S.headers["User-Agent"] = "kiri research (github.com/zuizui0223/kiri)"; S.get(dd.B + "index.php", timeout=60); R = []
    for p in su.PREF:
        r = S.post(dd.B + "top/station", data=dict(pd=str(p)), timeout=60); r.encoding = "utf-8"
        for m in r.json()["markers"]:
            if m.get("kind") != "station" or m.get("small") or m.get("ended"): continue
            t = m["title"]; g = lambda k: (lambda x: float(x[1]) + float(x[2]) / 60)(re.search(k + r"：(\d+)度([\d.]+)分", t)); R.append(dict(id=m["stid"], lat=g("北緯"), lon=g("東経"), z=float(re.search(r"標高：(-?[\d.]+)m", t)[1]), rain=m["kansoku"][0] == "1", rh=m["kansoku"][5] == "1"))  # noqa: E731
        time.sleep(4)
    D = pd.DataFrame(R).drop_duplicates("id"); ky = D.lat.between(*dd.BB[:2]) & D.lon.between(*dd.BB[2:]); D = D[D.rh & (ky | (D.z >= 400))].reset_index(drop=True); Path("wd").mkdir(exist_ok=True); D.to_csv("wd/stations.csv", index=False); print("OUT stations", len(D), "in Kyushu", int((D.lat.between(30, 34) & D.lon.between(129, 132.2)).sum()), "at 400 m or higher", int((D.z >= 400).sum()), flush=True); bad = [0]
    def run(el, ymd, step, hours=None):
        Q, O = [list(D.index[a:a + step]) for a in range(0, len(D), step)], []
        while Q:
            ix = Q.pop(0); r = dd.ask(S, D.id[ix], el, ymd, hours)
            if r is None:
                bad[0] += 1
                if bad[0] > 20: raise SystemExit("too many refusals; stopping")
                time.sleep(60); Q[:0] = [ix[:len(ix) // 2], ix[len(ix) // 2:]] if len(ix) > 1 else []; continue
            O += [(ix[k], e, t, v) for k, e, t, v in r]
        return O
    H, A = [], []
    for y, m in MO: n = pd.Period(f"{y}-{m:02d}").days_in_month; r = run(["201", "605"], (y, y, m, m, 1, n), 50, dd.HR); H += r; a = run(["101"], (y, y, m, m, 1, n), 100); A += a; print("OUT", y, m, "hourly", len(r), "daily rain", len(a), flush=True); pd.DataFrame(H, columns=["s", "e", "t", "v"]).to_pickle("wd/hour.pkl"); pd.DataFrame(A, columns=["s", "e", "t", "v"]).to_pickle("wd/rain.pkl")


def v20(fn, n):
    """A band of the V2.0 files as a full 500 m grid (share)."""
    import rasterio as rio
    with rio.open(glob.glob(f"z20/**/{fn}.tif", recursive=True)[0]) as r: a = r.read(r.descriptions.index(n) + 1).astype(np.float32); return np.where(a == r.nodata, np.nan, a * (r.scales[0] or 1))


def early():
    """Winter share of visible low cloud from the winters up to spring 2023 and from the later ones (all three times), on the 500 m grid."""
    import slope_japan as sj
    E = np.concatenate([np.load(glob.glob(f"hr/**/hr_{k}.npz", recursive=True)[0])["e"].astype(np.float32) for k in range(sj.NCH)], -1); q = np.load("p/px.npz"); o = []
    for k in (0, 1): n = E[k, :, 1]; v = np.where((n >= 40).all(0), (E[k, :, 0] / np.maximum(n, 1)).mean(0), np.nan); a = np.full((sj.NR, sj.NC), np.nan, np.float32); a[q["i"], q["j"]] = v; o.append(a)
    return o


def score():
    """Mean winter vapour pressure deficit at the stations from position alone and with one cloud variable, stations within 40 km left out."""
    import slope_japan as sj, kyushu_month as km, earthenv_direct as ed, winterfine as wf
    from scipy.ndimage import distance_transform_edt as edt
    rng = np.random.default_rng(0); D = pd.read_csv("wd/stations.csv"); h = pd.read_pickle("wd/hour.pkl"); h["t"] = pd.to_datetime(h.t); h["e"] = h.e.map({"201": "T", "605": "H"}); p = h.pivot_table(index=["s", "t"], columns="e", values="v").dropna().reset_index(); p["vpd"] = .6108 * np.exp(17.27 * p["T"] / (p["T"] + 237.3)) * (1 - p.H / 100); p["day"] = p.t.dt.normalize(); p["ym"] = p.t.dt.year * 100 + p.t.dt.month; r = pd.read_pickle("wd/rain.pkl"); r["t"] = pd.to_datetime(r.t); r = r.set_index(["s", "t"]).v; r = r[~r.index.duplicated()]; p["rain"] = r.reindex(pd.MultiIndex.from_frame(p[["s", "day"]])).to_numpy(); print("OUT hours", len(p), "stations", p.s.nunique(), "months", p.ym.nunique(), "rain known %.3f" % p.rain.notna().mean(), flush=True)
    def mean(x, need):
        """Mean of the six calendar months; each month = mean of its values; a station needs every month."""
        g = x.assign(m=x.t.dt.month).groupby(["s", "m"]).vpd.agg(["mean", "size"]).reset_index(); g = g[g["size"] >= need]; g = g.groupby("s")["mean"].agg(["mean", "size"]); return g[g["size"] == 6]["mean"]
    D["vpd"], D["dry"], D["pm"] = mean(p, 90), mean(p[p.rain < .5], 40), mean(p[p.t.dt.hour == 15], 45)
    P = D[["lat", "lon"]].to_numpy(); q = np.load("p/px.npz"); sea = edt(np.nan_to_num(km.full(q["z"], q)) > 0) * .5; D["sea"] = np.log1p([sea[int((sj.N - a) / sj.D), int((b - sj.W) / sj.D)] for a, b in P]); F1, F2 = "kiri_slope_cloud_500m_nov_apr_day", "kiri_slope_cloud_500m_total_estimate"; E, t = wf.ee_winter(); a, b = early(); L = {"冬の見えた低い雲（V2.0）": v20(F1, "day_low_nov_apr"), "**冬の総量（V2.0）**": v20(F1, "day_total_nov_apr"), "夏の総量": v20(F2, "total_low_cloud_estimate"), "冬の見えた低い雲（2023年春まで）": a, "冬の見えた低い雲（2023年秋から）": b}
    for n, x in L.items(): D[n] = km.sample(x, P)
    D["EarthEnvの11〜4月"] = ed.at(E, t, D.lon, D.lat); sn = v20("kiri_slope_cloud_500m_nov_apr_quality", "snow_mark_largest_month_percent"); D["snow"] = km.sample(np.where(sn == 255, np.nan, sn), P); N = list(L) + ["EarthEnvの11〜4月"]; print("OUT", D[["vpd", "dry", "pm", "snow", *N]].describe().round(3).to_string()); o = ["# 冬の雲と冬の乾き", "", "手順：docs/WINTERFINE_PLAN.md のB（計算前に固定）。気象庁の湿度計、9・15時、2023年11月〜2026年11月の11〜4月。", ""]
    F = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）"; ky = D.lat.between(30, 34) & D.lon.between(129, 132.2); ok = np.isfinite(D[["vpd", "dry", "pm", "sea", *N]]).all(1)  # noqa: E731
    for name, w, step in (("九州の全地点", ky, 2), ("全国の標高400 m以上（雪の印5%以下）", (D.z >= 400) & (D.snow <= 5), 1)):
        S = D[w & ok].reset_index(drop=True); Q = S[["lat", "lon"]].to_numpy(); DD = np.stack([dd.dist(x, y, Q[:, 0], Q[:, 1]) for x, y in Q]); C = np.stack([np.ones(len(S)), S.z / 1000, S.lat - S.lat.mean(), S.lon - S.lon.mean(), S.sea], 1); box = np.array([f"{int(x * step)}_{int(y * step)}" for x, y in Q]); ub = np.unique(box); o += [f"## {name}：{len(S)}地点（標高 {S.z.min():.0f}〜{S.z.max():.0f} m、400 m以上 {int((S.z >= 400).sum())}、雲の値のない地点 {int((w & ~ok).sum())}）", ""]
        def loo(A, y): return np.array([A[k] @ np.linalg.lstsq(A[DD[k] >= 40], y[DD[k] >= 40], rcond=None)[0] for k in range(len(y))])
        def boot(d): s_, n = np.array([d[box == b].sum() for b in ub]), np.array([(box == b).sum() for b in ub]); k_ = rng.integers(0, len(ub), (10000, len(ub))); x = s_[k_].sum(1) / n[k_].sum(1); return float(d.mean()), *np.quantile(x, [.025, .975])
        o += ["|足す変数|冬の飽差の誤差（kPa）|相関（標高などを引いた後）|誤差の差（95%区間）|降水のない日：誤差|同 差（95%区間）|15時だけ：差（95%区間）|", "|---|---:|---:|---|---:|---|---|"]; e0 = {y: abs(loo(C, S[y].to_numpy()) - S[y].to_numpy()) for y in ("vpd", "dry", "pm")}; o.append(f"|雲なし（標高・位置・海からの距離）|{e0['vpd'].mean():.4f}|—|—|{e0['dry'].mean():.4f}|—|—|")
        rs = lambda x: x - C @ np.linalg.lstsq(C, x, rcond=None)[0]  # noqa: E731
        for n in N: A = np.column_stack([C, S[n]]); e = {y: abs(loo(A, S[y].to_numpy()) - S[y].to_numpy()) for y in e0}; o.append(f"|{n}|{e['vpd'].mean():.4f}|{np.corrcoef(rs(S.vpd.to_numpy()), rs(S[n].to_numpy()))[0, 1]:+.2f}|{F(boot(e['vpd'] - e0['vpd']))}|{e['dry'].mean():.4f}|{F(boot(e['dry'] - e0['dry']))}|{F(boot(e['pm'] - e0['pm']))}|")
        A = np.column_stack([C, S[N[1]], S[N[2]]]); cf = np.linalg.lstsq(np.column_stack([C, S[N[1]]]), S.vpd, rcond=None)[0][-1]; e = abs(loo(A, S.vpd.to_numpy()) - S.vpd.to_numpy()); e2 = abs(loo(np.column_stack([C, S[N[2]]]), S.vpd.to_numpy()) - S.vpd.to_numpy()); e1 = abs(loo(np.column_stack([C, S[N[1]]]), S.vpd.to_numpy()) - S.vpd.to_numpy()); o += ["", f"平均の飽差 {S.vpd.mean():.3f} kPa（地点間のSD {S.vpd.std():.3f}）。冬の総量10ポイントあたりの飽差 {.1 * cf:+.3f} kPa（目印としての傾き。原因の大きさではない）", "", f"- 冬の総量と夏の総量を両方 − 夏の総量だけ：{F(boot(e - e2))}", f"- 冬の総量 − 夏の総量：{F(boot(e1 - e2))}", f"- 冬の総量と夏の総量の相関（地点間） {S[N[1]].corr(S[N[2]]):.2f}、冬の総量と標高 {S[N[1]].corr(S.z):.2f}", ""]
    Path("res").mkdir(exist_ok=True); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
