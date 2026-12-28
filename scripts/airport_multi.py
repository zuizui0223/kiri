"""Morning and afternoon totals with the V1.7 mean kept, against airport reports of 2020-2025 (docs/KYUSHU2_PLAN.md, G). fetch | score | build OUT. Aggregates only."""
import io, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
MON = [(y, m) for y in range(2020, 2026) for m in range(5, 11) if (y, m) >= (2020, 8)]


def fetch():
    import requests
    H = ("https://mesonet.agron.iastate.edu", "https://iem.weather.im"); r = next(x for x in (requests.get(h + "/geojson/network/JP__ASOS.geojson", timeout=60) for h in H) if x.ok); S = pd.DataFrame([dict(station=str(f["properties"].get("sid", f.get("id"))), lat=f["geometry"]["coordinates"][1], lon=f["geometry"]["coordinates"][0], elev=f["properties"].get("elevation", f["properties"].get("elev"))) for f in r.json()["features"]]); S["elev"] = pd.to_numeric(S.elev, errors="coerce"); S = S[S.lat.between(24, 46) & S.lon.between(122, 147)].dropna(); Path("ap").mkdir(exist_ok=True); S.to_csv("ap/meta.csv", index=False); print("OUT airports listed", len(S)); D = []
    for y, m in MON:
        e = pd.Timestamp(y, m, 1) + pd.offsets.MonthBegin(1); p = [("network", "JP__ASOS"), *[("data", f) for f in ("metar", "skyc1", "skyc2", "skyc3", "skyc4", "skyl1", "skyl2", "skyl3", "skyl4")], ("year1", y), ("month1", m), ("day1", 1), ("year2", e.year), ("month2", e.month), ("day2", 1), ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"), ("missing", "M"), ("trace", "T"), ("direct", "no"), ("report_type", "3")]
        for k in range(6):
            try:
                r = requests.get(H[k % 2] + "/cgi-bin/request/asos.py", params=p, timeout=240); r.raise_for_status(); a = pd.read_csv(io.StringIO(r.text), comment="#", dtype=str); a["t"] = pd.to_datetime(a.valid, errors="coerce"); a = a[a.station.isin(S.station) & a.t.dt.hour.isin([0, 6]) & (a.t.dt.minute == 0)]; assert len(a) > 500, len(a); D.append(a.drop(columns="valid")); print("OUT", y, m, len(a), "airports", a.station.nunique(), flush=True); break
            except Exception as x: print("OUT retry", y, m, str(x)[:80], flush=True); time.sleep(20 * (k + 1))  # noqa: BLE001
        else: raise SystemExit("no data")
        time.sleep(5)
    pd.concat(D).to_pickle("ap/ap.pkl")


def truth(cap=2000):
    a = pd.read_pickle("ap/ap.pkl").drop_duplicates(["station", "t"]); a["v"] = np.where(a.metar.str.contains(r"\b(?:CAVOK|SKC|NCD|CLR|NSC)\b", na=False), 0., np.nan)
    for i in range(1, 5): c = a[f"skyc{i}"].map(dict(FEW=1.5, SCT=3.5, BKN=6, OVC=8)); h = pd.to_numeric(a[f"skyl{i}"], errors="coerce") * .3048; a["v"] = np.fmax(a.v, np.where(c.notna() & h.notna(), np.where(h <= cap, c / 8, 0.), np.nan))
    a["h"] = a.t.dt.hour + 9; a["m"], a["d"], a["y"] = a.t.dt.month, a.t.dt.date, a.t.dt.year; p = a.pivot_table(index=["station", "y", "m", "d"], columns="h", values="v")[[9, 15]].dropna(); g = p.groupby(["station", "y", "m"]); q = g.mean()[g.size() >= 15].groupby(["station", "m"]).mean(); n = q.groupby("station").size(); yr = g.size().reset_index().groupby("station").y.nunique(); r = q.groupby("station").mean()[n == 6]; r["years"] = yr; return r.dropna()


def parts():
    """Stations and the fields needed for the C2 difference with and without neighbours."""
    import kyushu2 as k2, kyushu_month as km, kyushu_budget as kb
    q, s, P, f_, r, w1, g, W, Hh, pw, ph, t = km.setup(); _, a = kb.stations(); Th = np.stack([a[a.h == h].groupby("STATION")["mean"].mean().reindex(s.STATION).to_numpy() for h in (9, 15)], 1); mix = lambda X: (.6 * X[0] + .4 * X[1], X[3]); return s, P, f_, r, g, Th, mix(km.pub(*("warm_" + h for h in k2.HB))), mix(k2.hours(q)), pw, ph  # noqa: E731


def keep(S, d): d = np.sign(d) * np.minimum(abs(d), 2 * np.minimum(S, 1 - S)); return np.stack([S - d / 2, S + d / 2], -1)


def score():
    import kyushu_month as km
    rng = np.random.default_rng(0); s, P, f_, r, g, Th, LW, HH, pw, ph = parts(); ky, hill = s.ky.to_numpy(), s.z.to_numpy() >= 400; T = s["T"].to_numpy(); one = np.ones(len(s)); wh, hh = (np.stack([km.sample(x, P) for x in X], 1) for X in (LW, HH)); base = wh + hh * (f_ + g)[:, None]; dl = np.array([np.median(((Th - base) / hh)[~ky, k]) for k in (0, 1)]); rm = (Th - base) / hh - dl
    def boot(d, b, n=10000): u = np.unique(b); S, N = np.array([d[b == x].sum() for x in u]), np.array([(b == x).sum() for x in u]); i = rng.integers(0, len(u), (n, len(u))); v = S[i].sum(1) / N[i].sum(1); return float(d.mean()), *np.quantile(v, [.025, .975])
    nat = (Th - T[:, None])[~ky].mean(0); o = ["# 朝・昼すぎの層：V1.7の平均を保つ作り直し（G）", "", "手順：docs/KYUSHU2_PLAN.md のG", "", "|正解|地点|方法|2時刻の量の誤差|「15時−9時」の誤差|「15時−9時」の相関|", "|---|---:|---|---:|---:|---:|"]; F = lambda x: f"{x[0]:+.2f}（{x[1]:+.2f}〜{x[2]:+.2f}）"; R = {}  # noqa: E731
    TB = []
    def judge(name, S, C, Y, b, en=None):
        d = C[:, 1] - C[:, 0]; M = {"V1.7＋全国共通の差": S[:, None] + nat, "V1.8の候補（C2、平均を保たない）": C, "**平均を保つ（G）**": keep(S, d)}; E = {k: 100 * abs(x - Y).mean(1) for k, x in M.items()}; G_ = {k: 100 * abs((x[:, 1] - x[:, 0]) - (Y[:, 1] - Y[:, 0])) for k, x in M.items()}
        for k, x in M.items(): u = x[:, 1] - x[:, 0]; o.append(f"|{name}|{len(S)}|{k}|{E[k].mean():.2f}|{G_[k].mean():.2f}|{np.corrcoef(u, Y[:, 1] - Y[:, 0])[0, 1] if np.ptp(u) > 1e-6 else np.nan:.2f}|")
        if en: TB.append(dict(reference=en[0], stations=en[1], n=len(S), v1_8_1_mean_absolute_error_points=round(E[list(M)[2]].mean(), 2), bias_0900=round(100 * (M[list(M)[2]] - Y)[:, 0].mean(), 2), bias_1500=round(100 * (M[list(M)[2]] - Y)[:, 1].mean(), 2), v1_7_plus_mean_daily_change_mean_absolute_error_points=round(E[list(M)[0]].mean(), 2), v1_8_1_error_of_1500_minus_0900_points=round(G_[list(M)[2]].mean(), 2), v1_7_plus_mean_daily_change_error_of_1500_minus_0900_points=round(G_[list(M)[0]].mean(), 2), correlation_of_1500_minus_0900=round(float(np.corrcoef(M[list(M)[2]][:, 1] - M[list(M)[2]][:, 0], Y[:, 1] - Y[:, 0])[0, 1]), 2)))
        a, n = list(M)[0], list(M)[2]; return boot(E[n] - E[a], b), boot(G_[n] - G_[a], b)
    gh = np.stack([km.field(P, rm[:, k], one, 75, 1) for k in (0, 1)], 1); C = np.clip(base + hh * (dl + gh), 0, 1); S = np.clip(s.warm.to_numpy() + s.warm_high.to_numpy() * (f_ + g), 0, 1); bx = lambda a, b: np.array([f"{int(x)}_{int(y)}" for x, y in zip(a, b)]); R["目視144"] = judge("目視144地点", S, C, Th, bx(s.lat, s.lon), ("weather observers 1973-2019, stations within 40 km left out", "all stations")); R["目視400"] = judge("うち標高400 m以上", S[hill], C[hill], Th[hill], bx(s.lat, s.lon)[hill], ("weather observers 1973-2019, stations within 40 km left out", "all stations at 400 m or higher"))
    isl = s.isl.to_numpy(); [judge(n, S[m], C[m], Th[m], bx(s.lat, s.lon)[m], ("weather observers 1973-2019, stations within 40 km left out", e)) for n, m, e in (("うち九州", ky, "Kyushu (30-34N)"), ("うち南西諸島", isl, "Nansei Islands (south of 30N)"), ("うちほか", ~ky & ~isl, "rest of Japan"))]  # noqa: E731
    U = pd.read_csv("ap/meta.csv").set_index("station").join(truth(), how="inner"); Q = U[["lat", "lon"]].to_numpy(); D = km.km(Q, P); U["near"] = D.min(1); v = U.near.to_numpy() > 5; U, Q, D = U[v], Q[v], D[v]; zq = np.clip(U.elev.to_numpy() / 1000, 0, 2); fq = km.PA + km.PB * zq; gq = km.region(Q, P, r, one, 75, 1, 40); sw, sh = km.sample(pw, Q), km.sample(ph, Q); wq, hq = (np.stack([km.sample(x, Q) for x in X], 1) for X in (LW, HH)); gm = np.stack([km.region(Q, P, rm[:, k], one, 75, 1, 40) for k in (0, 1)], 1); Cq = np.clip(wq + hq * ((fq + gq)[:, None] + dl + gm), 0, 1); Sq = np.clip(sw + sh * (fq + gq), 0, 1); k = np.isfinite(Sq + Cq.sum(1)); Y = U[[9, 15]].to_numpy()
    R["空港"] = judge("空港、2020〜2025年", Sq[k], Cq[k], Y[k], bx(U.lat[k], U.lon[k]), ("airport reports 2020-2025 (approximate)", "airports more than 5 km from the observers' stations")); kq = k & U.lat.between(30, 34).to_numpy() & U.lon.between(129, 132.2).to_numpy(); judge("うち九州の空港", Sq[kq], Cq[kq], Y[kq], bx(U.lat[kq], U.lon[kq]), ("airport reports 2020-2025 (approximate)", "of these, Kyushu (30-34N)")); ok = all(R[n][1][2] < 0 and R[n][0][0] <= .1 for n in ("空港", "目視144"))
    o += ["", f"空港は通報の年数の中央値 {U.years[k].median():.0f}年。空港の雲量は雲層の階級からの近似。誤差はポイント。", "", "G − V1.7＋全国共通の差（95%区間）：", *(f"- {n}：量 {F(x[0])}、「15時−9時」 {F(x[1])}" for n, x in R.items()), "", f"→ **{'採用' if ok else '採用しない'}**"]; Path("res").mkdir(exist_ok=True); Path("pkg").mkdir(exist_ok=True); pd.DataFrame(TB).to_csv("pkg/validation_total_morning_afternoon.csv", index=False); json.dump(dict(ok=bool(ok)), open("res/verdict_g.json", "w")); Path("res/README_g.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


def build(out):
    """The adopted layer: V1.7 total kept as the mean of 09:00 and 15:00."""
    import rasterio as rio, rasterio.shutil  # noqa: F401
    with rio.open("mp/kiri_slope_cloud_500m_total_morning_afternoon.tif") as a, rio.open("z17/kiri_slope_cloud_500m_total_estimate.tif") as b, rio.open("z17/kiri_slope_cloud_500m_quality.tif") as c: C = a.read().astype(np.float32); S = b.read(1).astype(np.float32); p = a.profile; z = c.read(4).astype(float) * 20
    v = (C[0] < 65535) & (S < 65535); X = keep(np.where(v, S, 5000) * 1e-4, np.where(v, C[1] - C[0], 0) * 1e-4); print("OUT pixels", int(v.sum()), "mean of the two against V1.7, largest gap %.4f points" % (100 * abs(X.mean(-1) - S * 1e-4)[v].max()), "change from the first candidate: 09 h %.2f (sd %.2f), 15 h %.2f (sd %.2f)" % tuple(f(100 * (X[..., k] - C[k] * 1e-4)[v]) for k in (0, 1) for f in (np.mean, np.std)))
    t = p["transform"]; la, lo = t.f + (np.arange(p["height"]) + .5) * t.e, t.c + (np.arange(p["width"]) + .5) * t.a; K = v & ((la > 30) & (la < 34))[:, None] & ((lo > 129) & (lo < 132.2))[None]
    for n, m0 in (("Japan", v), ("Kyushu", K)):
        for a_, b_ in ((0, 200), (200, 600), (600, 1000), (1000, 1500), (1500, 3800)):
            m = m0 & (z >= a_) & (z < b_)
            if m.sum() > 50: print("OUT", n, f"{a_}-{b_} m", int(m.sum()), "09 h %.1f, 15 h %.1f, difference %.1f (sd %.1f)" % (100 * X[..., 0][m].mean(), 100 * X[..., 1][m].mean(), 100 * (X[..., 1] - X[..., 0])[m].mean(), 100 * (X[..., 1] - X[..., 0])[m].std()))
    o = Path(out); o.mkdir(exist_ok=True)
    with rio.open("t.tif", "w", driver="GTiff", width=p["width"], height=p["height"], count=2, dtype="uint16", crs=p["crs"], transform=p["transform"], nodata=65535, compress="deflate") as w:
        for k, d in enumerate(("total_0900", "total_1500")): w.write(np.where(v, np.round(X[..., k] * 1e4), 65535).astype(np.uint16), k + 1); w.set_band_description(k + 1, d)
        w.scales = [1e-4, 1e-4]
    rio.shutil.copy("t.tif", o / "kiri_slope_cloud_500m_total_morning_afternoon.tif", driver="COG", compress="DEFLATE", predictor="YES", overview_resampling="average")


if __name__ == "__main__": build(sys.argv[2]) if sys.argv[1] == "build" else dict(fetch=fetch, score=score)[sys.argv[1]]()
