"""Low cloud on rain-free summer days in Kyushu (docs/DRYDAY_PLAN.md). fetch | codes YEAR | score | build OUT. Station values stay out of Git."""
import csv, glob, io, json, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
B = "https://www.data.jma.go.jp/risk/obsdl/"; BB = (29.5, 34.5, 128.5, 132.7); KY = (30, 34, 129, 132.2); PR = (74, 81, 82, 83, 84, 85, 86, 87, 88); YS = range(2020, 2027); HR = (9, 15); SU = (7, 8, 9)
dist = lambda a, o, A, O: 111.2 * np.hypot(np.asarray(A) - a, (np.asarray(O) - o) * np.cos(np.radians(a)))  # noqa: E731


def ask(S, ids, el, ymd, hours=None):
    """One request to the JMA download page; returns rows (station number, element, time text, value), or None if refused."""
    f = dict(stationNumList=json.dumps(list(ids)), aggrgPeriod="9" if hours else "1", elementNumList=json.dumps([[e, ""] for e in el]), interAnnualType="1", ymdList=json.dumps([str(x) for x in ymd]), option="[]", downloadFlag="true", rmkFlag="1", disconnectFlag="1", youbiFlag="0", fukenFlag="0", kijiFlag="0", csvFlag="1", jikantaiFlag="1" if hours else "0", jikantaiList=json.dumps(list(hours)) if hours else "[]", ymdLiteral="1"); r = S.post(B + "show/table", data=f, timeout=300); time.sleep(12)
    if r.status_code != 200 or "attachment" not in (r.headers.get("Content-Disposition") or ""): print("OUT refused", ymd, len(ids), r.status_code, re.sub(r"<[^>]+>|\s+", " ", r.text)[:160], flush=True); return None
    T = list(csv.reader(io.StringIO(r.content.decode("cp932")))); h = next(i for i, x in enumerate(T) if len(x) > 1 and x[0].startswith("年月日")); el_, sub = T[h], next(x for x in T[h + 1:h + 4] if "品質情報" in x); c, k, R = 1, 0, []
    while c < len(el_):
        e = c + 1
        while e < len(el_) and sub[e]: e += 1
        q = c + sub[c:e].index("品質情報"); R += [(k // len(el), el[k % len(el)], x[0], float(x[c])) for x in T[h + 1:] if len(x) == len(el_) and x[0][:2] == "20" and x[c] and x[q] in ("8", "5")]; k += 1; c = e
    assert k == len(ids) * len(el), (k, len(ids), len(el)); return R


def fetch():
    import requests
    S = requests.Session(); S.headers["User-Agent"] = "kiri research (github.com/zuizui0223/kiri)"; S.get(B + "index.php", timeout=60); R = []
    for p in PR:
        r = S.post(B + "top/station", data=dict(pd=str(p)), timeout=60); r.encoding = "utf-8"
        for m in r.json()["markers"]:
            if m.get("kind") != "station" or m.get("small") or m.get("ended"): continue
            t = m["title"]; g = lambda k: (lambda x: float(x[1]) + float(x[2]) / 60)(re.search(k + r"：(\d+)度([\d.]+)分", t)); R.append(dict(id=m["stid"], lat=g("北緯"), lon=g("東経"), z=float(re.search(r"標高：(-?[\d.]+)m", t)[1]), rain=m["kansoku"][0] == "1", rh=m["kansoku"][5] == "1"))  # noqa: E731
        time.sleep(4)
    D = pd.DataFrame(R).drop_duplicates("id"); D = D[D.lat.between(*BB[:2]) & D.lon.between(*BB[2:])].reset_index(drop=True); print("OUT stations", len(D), "with rain", int(D.rain.sum()), "with humidity", int(D.rh.sum()), "humidity at 400 m or higher", int((D.rh & (D.z >= 400)).sum()), flush=True); Path("dr").mkdir(exist_ok=True); D.to_csv("dr/stations.csv", index=False); bad = [0]
    def run(U, el, ymd, step, hours=None):
        Q, O = [list(U.index[a:a + step]) for a in range(0, len(U), step)], []
        while Q:
            ix = Q.pop(0); r = ask(S, D.id[ix], el, ymd, hours)
            if r is None:
                bad[0] += 1
                if bad[0] > 14: raise SystemExit("too many refusals; stopping")
                time.sleep(60); Q[:0] = [ix[:len(ix) // 2], ix[len(ix) // 2:]] if len(ix) > 1 else []; continue
            O += [(ix[k], e, t, v) for k, e, t, v in r]
        return O
    A = []
    for y in YS:
        for a, b in (((5, 1), (7, 31)), ((8, 1), (10, 31))):
            if (y, a[0]) < (2020, 8): continue
            r = run(D[D.rain], ["101"], (y, y, a[0], b[0], a[1], b[1]), 60); A += r; print("OUT rain", y, a[0], len(r), flush=True)
    a = pd.DataFrame(A, columns=["s", "e", "t", "v"]); a["t"] = pd.to_datetime(a.t); a[["s", "t", "v"]].to_pickle("dr/rain.pkl"); H = []
    for y in (2024, 2025, 2026):
        for m in range(5, 11): r = run(D[D.rh], ["201", "101", "605"], (y, y, m, m, 1, pd.Period(f"{y}-{m:02d}").days_in_month), 35, HR); H += r; print("OUT hourly", y, m, len(r), flush=True)
    h = pd.DataFrame(H, columns=["s", "e", "t", "v"]); h["t"] = pd.to_datetime(h.t); h.to_pickle("dr/hour.pkl")


def window(q):
    import slope_japan as sj
    la, lo = sj.latc(q["i"]), sj.lonc(q["j"]); return np.flatnonzero((la > KY[0]) & (la < KY[1]) & (lo > KY[2]) & (lo < KY[3]))


def codes(year):
    """Classes of every look on the Kyushu pixels, by date (JST) and time of day."""
    import slope_v1 as sv
    q = np.load("p/px.npz"); w = window(q); ch = np.array_split(np.arange(len(q["z"])), sv.NCH); O, T = [], []
    for f in sorted(glob.glob(f"y/**/m_{year}-*.npz", recursive=True)):
        m = f[-11:-4]
        if not 5 <= int(m[-2:]) <= 11: continue
        t = pd.to_datetime(np.load(f)["t"], format="ISO8601") + pd.Timedelta(hours=9); O.append(np.concatenate([np.load(glob.glob(f"y/**/c{k}_{m}.npz", recursive=True)[0])["y"][:, w[(w >= ch[k][0]) & (w <= ch[k][-1])] - ch[k][0]] for k in range(sv.NCH)], 1)); T += [x.strftime("%Y%m%d%H") for x in t]
    O, T = np.concatenate(O), np.array(T); k = np.array([5 <= int(x[4:6]) <= 10 for x in T]); Path("kc").mkdir(exist_ok=True); np.savez_compressed(f"kc/k_{year}.npz", y=O[k], t=T[k]); print("OUT", year, O[k].shape, "low %.3f hidden %.3f clear %.3f" % tuple((O[k] == c).sum() / (O[k] < 255).sum() for c in (1, 2, 0)))


def rainfield(D, W, la, lo, drop=None):
    """Weights of the three nearest gauges (inverse distance) for each target; drop = gauges closer than this many km are not used."""
    X = D[["lat", "lon"]].to_numpy(); d = np.stack([dist(a, o, X[:, 0], X[:, 1]) for a, o in zip(la, lo)]) if len(la) < 5000 else np.concatenate([111.2 * np.hypot(X[:, 0] - la[k:k + 5000, None], (X[:, 1] - lo[k:k + 5000, None]) * np.cos(np.radians(la[k:k + 5000, None]))) for k in range(0, len(la), 5000)])
    if drop is not None: d = np.where(d < drop, 1e6, d)
    i = np.argsort(d, 1)[:, :3]; w = 1 / np.maximum(np.take_along_axis(d, i, 1), 1); return i, (w / w.sum(1, keepdims=True)).astype(np.float32)


def dryness(W, i, w):
    """Rain-free (1), rainy (0) or unknown (-1) by day and target."""
    v = np.isfinite(W); s = sum(np.where(v[:, i[:, k]], np.nan_to_num(W[:, i[:, k]]), 0) * w[:, k] for k in range(3)); n = sum(v[:, i[:, k]] * w[:, k] for k in range(3)); return np.where(n >= .5, (s / np.maximum(n, 1e-6) < 1).astype(np.int8), -1).astype(np.int8)


def rain():
    D = pd.read_csv("dr/stations.csv"); r = pd.read_pickle("dr/rain.pkl"); g = r.pivot_table(index="t", columns="s", values="v"); U = D.loc[g.columns].reset_index(drop=True); return U, g.to_numpy(np.float32), pd.DatetimeIndex(g.index)


def layers(kc, dry, days, years, months):
    """Shares by month then averaged: low and clear on rain-free days and on all days; drying days a summer and the longest run (mean of the years)."""
    P = dry.shape[1]; Z = lambda: np.zeros((len(months), P), np.float32); A = {k: Z() for k in ("dl", "dc", "dn", "al", "ac", "an")}; st, sn, run = np.zeros(P, np.float32), 0, np.zeros(P, np.float32); at = {d.strftime("%Y%m%d"): k for k, d in enumerate(days)}  # noqa: E731
    for y in years:
        q = kc[y]; Y, t = q["y"], q["t"]; ds = sorted({x[:8] for x in t if int(x[4:6]) in months}); cur, best, tot, nd = np.zeros(P, np.int16), np.zeros(P, np.int16), np.zeros(P, np.int32), 0
        for d in ds:
            if d not in at: continue
            o = Y[t.astype("U8") == d] if False else Y[np.char.startswith(t, d)]; m = months.index(int(d[4:6])); f = dry[at[d]] == 1; lo, cl, va = (o == 1).sum(0), (o == 0).sum(0), (o < 255).sum(0); A["al"][m] += lo; A["ac"][m] += cl; A["an"][m] += va; A["dl"][m] += lo * f; A["dc"][m] += cl * f; A["dn"][m] += va * f; s = f & (cl >= 3); cur = np.where(s, cur + 1, 0); best = np.maximum(best, cur); tot += s; nd += 1
        if set(months) <= {int(x[4:6]) for x in ds} and nd > 25 * len(months): st += tot; run += best; sn += 1
    r = lambda a, n, need: np.where((A[n] >= need).all(0), (A[a] / np.maximum(A[n], 1)).mean(0), np.nan).astype(np.float32); return dict(dry_low=r("dl", "dn", 30), dry_clear=r("dc", "dn", 30), all_low=r("al", "an", 30), all_clear=r("ac", "an", 30), dry_share=r("dn", "an", 30), dry_days=st / max(sn, 1), run=run / max(sn, 1), full_years=sn)  # noqa: E731


def score():
    import slope_japan as sj, kyushu_month as km, earthenv_direct as ed, rasterio as rio
    from scipy.ndimage import distance_transform_edt as edt
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); w = window(q); gi, gj = q["i"][w].astype(int), q["j"][w].astype(int); la, lo = sj.latc(gi), sj.lonc(gj); D = pd.read_csv("dr/stations.csv"); U, W, days = rain(); o = ["# 雨のない夏の日の低い雲（九州）：結果", "", "手順：docs/DRYDAY_PLAN.md", ""]
    i, c = rainfield(U, W, U.lat.to_numpy(), U.lon.to_numpy(), .5); e = dryness(W, i, c); ok = (e >= 0) & np.isfinite(W); k = ok & days.month.isin(SU)[:, None]; tr = W < 1; o += [f"雨量計 {len(U)}、日数 {len(days)}。雨量計を1つずつ抜いた時の「雨のない日」の正しさ（7〜9月）：一致 {100 * (e == tr)[k].mean():.0f}%、雨のない日を当てた割合 {100 * (e == 1)[k & tr].mean():.0f}%、「雨のない日」とした日のうち本当に雨がない割合 {100 * tr[k & (e == 1)].mean():.0f}%", ""]
    h = pd.read_pickle("dr/hour.pkl"); h = h[h.t.dt.month.isin(SU)]; h["e"] = h.e.map({"201": "T", "101": "R", "605": "H"}); p = h.pivot_table(index=["s", "t"], columns="e", values="v").dropna().reset_index(); p["day"] = p.t.dt.normalize(); p["vpd"] = .6108 * np.exp(17.27 * p["T"] / (p["T"] + 237.3)) * (1 - p.H / 100); rd = pd.read_pickle("dr/rain.pkl").set_index(["s", "t"]).v; p["dayrain"] = rd.reindex(pd.MultiIndex.from_frame(p[["s", "day"]])).to_numpy(); p = p[p.dayrain < 1]; p["m"] = p.t.dt.month; g = p.groupby(["s", "m"]).vpd.agg(["mean", "size"]).reset_index(); g = g[g["size"] >= 60]; v = g.groupby("s")["mean"].agg(["mean", "size"]); v = v[v["size"] == 3]["mean"]; hot = p.groupby("s").vpd.apply(lambda x: float((x > 1.5).mean())); S = D.loc[v.index].assign(vpd=v, hot=hot).query("lat > 30 and lat < 34 and lon > 129 and lon < 132.2").copy(); print("OUT humidity stations used", len(S), "at 400 m or higher", int((S.z >= 400).sum()), "mean VPD %.2f" % S.vpd.mean(), flush=True)
    kc = {}
    for y in YS: z = np.load(glob.glob(f"kc/**/k_{y}.npz", recursive=True)[0]); kc[y] = dict(y=z["y"], t=z["t"])
    # station pixels: 3 x 3 pixels around each station, rain without the station's own gauge
    pos = {(a, b): n for n, (a, b) in enumerate(zip(gi, gj))}; X = {}; MM = list(SU)
    for s in S.itertuples():
        a, b = int((sj.N - s.lat) / sj.D), int((s.lon - sj.W) / sj.D); n = [pos[(a + di, b + dj)] for di in (-1, 0, 1) for dj in (-1, 0, 1) if (a + di, b + dj) in pos]
        if len(n) < 4: continue
        ii, cc = rainfield(U, W, np.array([s.lat]), np.array([s.lon]), .5); d = np.repeat(dryness(W, ii, cc), len(n), 1); L = layers({y: dict(y=kc[y]["y"][:, n], t=kc[y]["t"]) for y in range(2020, 2024)}, d, days, range(2020, 2024), MM); X[s.Index] = {k_: float(np.nanmean(x)) for k_, x in L.items()}
    S = S.join(pd.DataFrame(X).T, how="inner"); zz = km.full(q["z"], q); sea = edt(np.nan_to_num(zz) > 0) * .5; P = S[["lat", "lon"]].to_numpy(); S["sea"] = np.log1p([sea[int((sj.N - a) / sj.D), int((b - sj.W) / sj.D)] for a, b in P]); M7 = []
    with rio.open("z17/kiri_slope_cloud_500m_total_by_month.tif") as r:
        for n in ("jul", "aug", "sep"): x = r.read(r.descriptions.index("total_" + n) + 1); M7.append(km.sample(np.where(x == 65535, np.nan, x * 1e-4), P))
    S["total"] = np.mean(M7, 0); E, t = ed.ee(); S["ee"] = np.mean([ed.at(E[k_], t, S.lon, S.lat) for k_ in (2, 3, 4)], 0); S = S.dropna(subset=["dry_low", "dry_clear", "all_clear", "total", "ee", "sea"]); P = S[["lat", "lon"]].to_numpy(); DD = np.stack([dist(a, b, P[:, 0], P[:, 1]) for a, b in P]); one = np.ones(len(S)); C = np.stack([one, S.z / 1000, S.lat - 32, S.lon - 130.6, S.sea], 1)
    def loo(A, y): r = np.zeros(len(y)); [r.__setitem__(k_, A[k_] @ np.linalg.lstsq(A[DD[k_] >= 40], y[DD[k_] >= 40], rcond=None)[0]) for k_ in range(len(y))]; return r
    VV = {"雲なし": None, "EarthEnv（7〜9月）": "ee", "V1.7の総量（7〜9月）": "total", "全部の日：低い雲が見える割合": "all_low", "全部の日：晴れている割合": "all_clear", "(a) 雨のない日：低い雲が見える割合": "dry_low", "**(b) 雨のない日：晴れている割合**": "dry_clear", "(c) 乾く日の日数": "dry_days"}; box = np.array([f"{int(a * 2)}_{int(b * 2)}" for a, b in P]); ub = np.unique(box)
    def boot(d): s_, n = np.array([d[box == b].sum() for b in ub]), np.array([(box == b).sum() for b in ub]); k_ = rng.integers(0, len(ub), (10000, len(ub))); x = s_[k_].sum(1) / n[k_].sum(1); return float(d.mean()), *np.quantile(x, [.025, .975])
    o += [f"## 湿度計での確かめ（九州の{len(S)}地点、うち標高400 m以上 {int((S.z >= 400).sum())}。雨のない日の昼9〜15時、7〜9月、2024〜2026年。地図の側は2020〜2023年）", "", "|足す変数|飽差の誤差（kPa）|相関（標高・位置・海からの距離を引いた後）|飽差1.5 kPa超の時間の割合の誤差（%）|", "|---|---:|---:|---:|"]; er = {}
    for n, k_ in VV.items(): A = C if k_ is None else np.column_stack([C, S[k_]]); er[n] = abs(loo(A, S.vpd.to_numpy()) - S.vpd.to_numpy()); hh = abs(loo(A, S.hot.to_numpy()) - S.hot.to_numpy()); rs = lambda x: x - C @ np.linalg.lstsq(C, x, rcond=None)[0]; o.append(f"|{n}|{er[n].mean():.4f}|{'—' if k_ is None else format(np.corrcoef(rs(S.vpd.to_numpy()), rs(S[k_].to_numpy()))[0, 1], '+.2f')}|{100 * hh.mean():.2f}|")  # noqa: E731
    K = list(VV); F = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）"; main = boot(er[K[6]] - er[K[4]]); go = main[2] < 0; o += ["", f"平均の飽差 {S.vpd.mean():.2f} kPa（地点間のSD {S.vpd.std():.2f}）", "", "誤差の差（kPa、95%区間）：", f"- **(b) − 全部の日の晴れ：{F(main)}**", f"- (b) − 雲なし：{F(boot(er[K[6]] - er[K[0]]))}", f"- (b) − EarthEnv：{F(boot(er[K[6]] - er[K[1]]))}", f"- V1.7の総量 − 雲なし：{F(boot(er[K[2]] - er[K[0]]))}", f"- 事後：全部の日の低い雲 − 雲なし：{F(boot(er[K[3]] - er[K[0]]))}", f"- 事後：(c) − 雲なし：{F(boot(er[K[7]] - er[K[0]]))}", f"- 事後：(c) − 全部の日の低い雲：{F(boot(er[K[7]] - er[K[3]]))}", "", f"層どうしの相関（地点間）：(b) と全部の日の晴れ {S.dry_clear.corr(S.all_clear):.2f}、(b) とV1.7の総量 {S.dry_clear.corr(S.total):.2f}", "", f"→ **{'雨のない日に分ける価値がある。九州の地図を作る' if go else '全部の日の地図と同じ情報。地図は増やさない'}**"]; Path("res").mkdir(exist_ok=True); json.dump(dict(ok=bool(go)), open("res/verdict.json", "w")); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


def hill():
    U = pd.read_csv("am/stations.csv"); near = json.load(open("am/near.json")); return U, U.id.isin(near).to_numpy()


def mcodes(year):
    """Classes of every look on the 3 x 3 pixels around each mountain humidity station."""
    import slope_japan as sj, slope_v1 as sv
    q = np.load("p/px.npz"); fl = np.full((sj.NR, sj.NC), -1, np.int64); fl[q["i"], q["j"]] = np.arange(len(q["z"])); U, h = hill(); H = U[h]; a, b = ((sj.N - H.lat.to_numpy()) / sj.D).astype(int), ((H.lon.to_numpy() - sj.W) / sj.D).astype(int); P = np.stack([fl[a + i, b + j] for i in (-1, 0, 1) for j in (-1, 0, 1)], 1); ch = np.array_split(np.arange(len(q["z"])), sv.NCH); O, T = [], []
    for f in sorted(glob.glob(f"y/**/m_{year}-*.npz", recursive=True)):
        m = f[-11:-4]
        if not 5 <= int(m[-2:]) <= 11: continue
        t = pd.to_datetime(np.load(f)["t"], format="ISO8601") + pd.Timedelta(hours=9); C = np.full((len(t),) + P.shape, 255, np.uint8)
        for k in range(sv.NCH):
            w = (P >= ch[k][0]) & (P <= ch[k][-1])
            if w.any(): C[:, w] = np.load(glob.glob(f"y/**/c{k}_{m}.npz", recursive=True)[0])["y"][:, P[w] - ch[k][0]]
        O.append(C); T += [x.strftime("%Y%m%d%H") for x in t]
    O, T = np.concatenate(O), np.array(T); k = np.array([5 <= int(x[4:6]) <= 10 for x in T]); Path("mc").mkdir(exist_ok=True); np.savez_compressed(f"mc/m_{year}.npz", y=O[k], t=T[k], id=H.id.to_numpy().astype(str)); print("OUT", year, O[k].shape, "stations with pixels", int((P >= 0).any(1).sum()))


def mountain():
    import slope_japan as sj, kyushu_month as km
    from scipy.ndimage import distance_transform_edt as edt
    rng = np.random.default_rng(0); U, h = hill(); H = U[h].reset_index(drop=True); YY = (2024, 2025, 2026); V, F = {}, {}; Q = {y: np.load(glob.glob(f"mc/**/m_{y}.npz", recursive=True)[0]) for y in YY}
    for y in YY:
        for m in range(5, 11):
            X = np.load(glob.glob(f"am/**/am_{y}-{m:02d}.npz", recursive=True)[0])["x"][h]; t, p, r = X[..., 0], X[..., 1], X[..., 2]; ok = np.isfinite(p).sum(2) >= 8; F[y, m] = np.where(ok, np.nansum(p, 2) == 0, False); e = (.6108 * np.exp(17.27 * t / (t + 237.3)) * (1 - r / 100))[:, :, 2:]; e = np.where(np.isfinite(e).sum(2) >= 6, np.nanmean(e, 2), np.nan); e = np.where(F[y, m], e, np.nan); V[y, m] = np.where(np.isfinite(e).sum(1) >= 5, np.nanmean(e, 1), np.nan)
    def cloud(y, MM):
        """Sums over days by month for one year: low, clear, looks on all days and on rain-free days, drying days."""
        q, D = Q[y], {}; yy, t = q["y"], q["t"]
        for m in MM:
            S = np.zeros((7, len(H)))
            for d in range(1, pd.Period(f"{y}-{m:02d}").days_in_month + 1):
                o = yy[np.char.startswith(t, f"{y}{m:02d}{d:02d}")]
                if not len(o): continue
                lo, cl, va = ((o == 1).mean(2).sum(0), (o == 0).mean(2).sum(0), (o < 255).mean(2).sum(0)); f = F[y, m][:, d - 1]; S += np.stack([lo, cl, va, lo * f, cl * f, va * f, (f & (cl >= 2.75)) * 1.])
            D[m] = S
        return D
    zz = np.load("p/px.npz"); sea = edt(np.nan_to_num(km.full(zz["z"], zz)) > 0) * .5; P = H[["lat", "lon"]].to_numpy(); DD = np.stack([dist(a, b, P[:, 0], P[:, 1]) for a, b in P]); C = np.stack([np.ones(len(H)), H.z / 1000, H.lat - 36, (H.lat - 36) ** 2 / 10, H.lon - 137, np.log1p([sea[int((sj.N - a) / sj.D), int((b - sj.W) / sj.D)] for a, b in P])], 1); box = np.array([f"{int(a)}_{int(b)}" for a, b in P]); o = ["", "# 追加H2：全国の標高400 m以上の湿度計", "", "手順：docs/DRYDAY_PLAN.md のH2。雲は、飽差の年を除いた2年から。", ""]; N = ["雲なし", "全部の日：低い雲が見える割合", "全部の日：晴れている割合", "(a) 雨のない日：低い雲が見える割合", "**(b) 雨のない日：晴れている割合**", "(c) 乾く日の日数"]; ok2 = False
    for MM, name in (((7, 8, 9), "7〜9月（主）"), ((5, 6, 7, 8, 9, 10), "5〜10月（参考）")):
        K = {y: cloud(y, MM) for y in YY}; er = {n: np.full((3, len(H)), np.nan) for n in N}; pc = {n: [] for n in N}; lv = []
        for k, y in enumerate(YY):
            v = np.mean([V[y, m] for m in MM], 0); S = {m: sum(K[a][m] for a in YY if a != y) for m in MM}; sh = lambda a, b: np.mean([S[m][a] / np.where(S[m][b] >= 16, S[m][b], np.nan) for m in MM], 0); X = [None, sh(0, 2), sh(1, 2), sh(3, 5), sh(4, 5), sum(S[m][6] for m in MM) / 2]; g = np.isfinite(v + sum(X[1:])); lv.append((int(g.sum()), v[g].mean(), v[g].std(), np.corrcoef(X[2][g], X[4][g])[0, 1]))  # noqa: E731
            for n, x in zip(N, X):
                A = C if x is None else np.column_stack([C, x])
                for i in np.flatnonzero(g): w = g & (DD[i] >= 40); er[n][k, i] = abs(A[i] @ np.linalg.lstsq(A[w], v[w], rcond=None)[0] - v[i])
                if x is not None: rs = lambda u: u - C[g] @ np.linalg.lstsq(C[g], u, rcond=None)[0]; pc[n].append(np.corrcoef(rs(v[g]), rs(x[g]))[0, 1])  # noqa: E731
        E = {n: np.nanmean(e, 0) for n, e in er.items()}; g = np.isfinite(E[N[0]]); ub = np.unique(box[g])
        def boot(d): s_, n = np.array([d[g & (box == b)].sum() for b in ub]), np.array([(g & (box == b)).sum() for b in ub]); k_ = rng.integers(0, len(ub), (10000, len(ub))); x = s_[k_].sum(1) / n[k_].sum(1); return float(d[g].mean()), *np.quantile(x, [.025, .975])
        G = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）"; o += [f"## {name}：{int(g.sum())}地点（年ごとに {'、'.join(str(x[0]) for x in lv)}）、飽差の平均 {np.mean([x[1] for x in lv]):.2f} kPa（地点間のSD {np.mean([x[2] for x in lv]):.2f}）、(b) と全部の日の晴れの相関 {np.mean([x[3] for x in lv]):.2f}", "", "|足す変数|飽差の誤差（kPa）|相関（標高などを引いた後、3年の平均）|雲なしとの差（95%区間）|", "|---|---:|---:|---:|"] + [f"|{n}|{E[n][g].mean():.4f}|{np.mean(pc[n]):+.2f}|{G(boot(E[n] - E[N[0]]))}|" if n != N[0] else f"|{n}|{E[n][g].mean():.4f}|—|—|" for n in N]; mn = boot(E[N[4]] - E[N[2]]); o += ["", f"- **(b) − 全部の日の晴れ：{G(mn)}**", f"- (a) − 全部の日の低い雲：{G(boot(E[N[3]] - E[N[1]]))}", ""]  # noqa: E731
        if len(MM) == 3: ok2 = mn[2] < 0
    o += [f"→ **{'九州の「雨のない日」の地図を作る' if ok2 else '山でも、雨のない日に分ける価値は確かめられない。地図は作らない'}**"]; open("res/README.md", "a").write("\n".join(o) + "\n"); json.dump(dict(ok=bool(ok2)), open("res/verdict_h2.json", "w")); print("\n".join(o))


if __name__ == "__main__": dict(codes=codes, mcodes=mcodes)[sys.argv[1]](int(sys.argv[2])) if "codes" in sys.argv[1] else dict(fetch=fetch, score=score, mountain=mountain)[sys.argv[1]]()
