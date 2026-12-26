"""Fog as plants meet it: saturated, rain-free air on slopes under low cloud (docs/PLANT_FOG_PLAN.md). fetch | score"""
import sys, glob, json, re, time, io, csv
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, slope_v1 as sv
B = "https://www.data.jma.go.jp/risk/obsdl/"; PREF = [*range(11, 25), *range(31, 37), *range(40, 47), *range(48, 58), *range(60, 70), *range(71, 75), *range(81, 89), 91]; HRS = list(range(7, 16)); MON = [(y, m) for y in (2024, 2025, 2026) for m in range(5, 11)]


def dist(a, o, A, O): return 111.2 * np.hypot(A - a, (O - o) * np.cos(np.radians(a)))


def stations(S):
    R = []
    for p in PREF:
        r = S.post(B + "top/station", data=dict(pd=str(p)), timeout=60); r.raise_for_status(); r.encoding = "utf-8"
        for m in r.json()["markers"]:
            if m.get("kind") != "station" or m.get("small") or m.get("ended") or m["kansoku"][5] != "1": continue
            t = m["title"]; g = lambda k: (lambda x: float(x[1]) + float(x[2]) / 60)(re.search(k + r"：(\d+)度([\d.]+)分", t)); R.append(dict(id=m["stid"], name=m["stname"], pref=p, lat=g("北緯"), lon=g("東経"), z=float(re.search(r"標高：(-?[\d.]+)m", t)[1])))  # noqa: E731
        time.sleep(3)
    return pd.DataFrame(R).drop_duplicates("id").reset_index(drop=True)


def fetch():
    import requests
    S = requests.Session(); S.headers["User-Agent"] = "kiri research (github.com/zuizui0223/kiri)"; S.get(B + "index.php", timeout=60); D = stations(S); print("OUT humidity stations", len(D), "at or above 400 m", int((D.z >= 400).sum()), "500 m", int((D.z >= 500).sum())); hi = D[(D.z >= 400) & D.lat.between(28, 46)]; low = set(); near = {}
    for r in hi.itertuples(): d = dist(r.lat, r.lon, D.lat, D.lon); k = D[(d <= 60) & (D.z <= 400) & (D.z <= r.z - 200)].index; k = k[np.argsort(d[k])][:5]; near[r.id] = [(D.id[i], float(d[i])) for i in k]; low |= set(D.id[k])
    U = D[D.id.isin(set(hi.id) | low)].reset_index(drop=True); print("OUT sites", len(hi), "with lowland partners", sum(len(v) > 0 for v in near.values()), "lowland", len(low), "total", len(U), flush=True); Path("am").mkdir(exist_ok=True); U.to_csv("am/stations.csv", index=False); json.dump(near, open("am/near.json", "w")); bad = 0
    for y, mo in MON:
        nd = pd.Period(f"{y}-{mo:02d}").days_in_month; X = np.full((len(U), nd, len(HRS), 3), np.nan, np.float32); step = 40; q = [list(range(a, min(a + step, len(U)))) for a in range(0, len(U), step)]
        while q:
            ix = q.pop(0); f = dict(stationNumList=json.dumps(list(U.id[ix])), aggrgPeriod="9", elementNumList=json.dumps([["201", ""], ["101", ""], ["605", ""]]), interAnnualType="1", ymdList=json.dumps([str(y), str(y), str(mo), str(mo), "1", str(nd)]), option="[]", downloadFlag="true", rmkFlag="1", disconnectFlag="1", youbiFlag="0", fukenFlag="0", kijiFlag="0", csvFlag="1", jikantaiFlag="1", jikantaiList=json.dumps([HRS[0], HRS[-1]]), ymdLiteral="1"); r = S.post(B + "show/table", data=f, timeout=300); time.sleep(12)
            if r.status_code != 200 or "attachment" not in (r.headers.get("Content-Disposition") or ""):
                bad += 1; print("OUT refused", y, mo, len(ix), r.status_code, re.sub(r"<[^>]+>|\s+", " ", r.text)[:200], flush=True)
                if bad > 12: raise SystemExit("too many refusals; stopping")
                time.sleep(60); q[:0] = [ix[:len(ix) // 2], ix[len(ix) // 2:]] if len(ix) > 1 else []; continue
            T = list(csv.reader(io.StringIO(r.content.decode("cp932")))); h = next(i for i, x in enumerate(T) if len(x) > 1 and x[0].startswith("年月日")); nm, el, sub = T[h - 1], T[h], next(x for x in T[h + 1:h + 4] if "品質情報" in x); col, c = [], 1
            while c < len(el):
                e = c + 1
                while e < len(el) and sub[e]: e += 1
                col.append((nm[c], el[c], c, c + sub[c:e].index("品質情報"))); c = e
            assert len(col) == 3 * len(ix), (len(col), len(ix))
            for k, (n, e, c, qc) in enumerate(col):
                s = ix[k // 3]; assert n.split("（")[0] == U.name[s].split("（")[0], (n, U.name[s]); v = ["気温", "降水量", "相対湿度"].index(re.match(r"[^(（]+", e)[0])
                for x in T[h + 1:]:
                    if len(x) == len(el) and x[0][:2] == "20" and x[c] and x[qc] in ("8", "5"): d_, hh = x[0].split(" "); X[s, int(d_.split("/")[2]) - 1, int(hh.split(":")[0]) - HRS[0], v] = float(x[c])
        np.savez_compressed(f"am/am_{y}-{mo:02d}.npz", x=X); ok = np.isfinite(X[..., 2]).mean((1, 2)) > .5; print("OUT", y, mo, "stations with humidity", int(ok.sum()), "sites", int(ok[U.id.isin(set(hi.id))].sum()), "saturated share at sites %.3f" % np.nanmean(X[U.id.isin(set(hi.id)).to_numpy()][..., 2] >= 98), flush=True)


def table():
    """One row per site and kiri time."""
    U = pd.read_csv("am/stations.csv"); near = json.load(open("am/near.json")); pos = {s: i for i, s in enumerate(U.id)}; q = np.load("p/px.npz"); fl = np.full((sj.NR, sj.NC), -1, np.int64); fl[q["i"], q["j"]] = np.arange(len(q["z"])); zz = np.full((sj.NR, sj.NC), np.nan, np.float32); zz[q["i"], q["j"]] = q["z"]; H = U[U.id.isin(near)].copy(); i, j = np.round((sj.N - H.lat) / sj.D - .5).astype(int), np.round((H.lon - sj.W) / sj.D - .5).astype(int); H["px"] = fl[i, j]; H["zpx"] = zz[i, j]; H["rel5"] = [H.z.iloc[n] - np.nanmin(zz[a - 10:a + 11, b - 11:b + 12]) for n, (a, b) in enumerate(zip(i, j))]; H = H[H.px >= 0]; ch = np.array_split(np.arange(len(q["z"])), sv.NCH); wc = np.array([next(k for k, c in enumerate(ch) if c[0] <= p <= c[-1]) for p in H.px]); R = []
    two = bool(glob.glob("y/**/c0_*.npz", recursive=True))
    for y, mo in MON:
        m = f"{y}-{mo:02d}"; F = glob.glob(f"am/**/am_{m}.npz", recursive=True); G = glob.glob(f"hh/**/hh_{m}.npz", recursive=True)
        if not F or not G: print("OUT skip", m); continue
        X = np.load(F[0])["x"]; T = pd.to_datetime(np.load(G[0])["t"], format="ISO8601"); J = T + pd.Timedelta(hours=9); C = np.empty((len(T), len(H)), np.uint8); C3 = np.full_like(C, 255)
        for k in set(wc): a = np.load(glob.glob(f"cl/**/p2_{m}_{k}.npz", recursive=True)[0])["y"]; w = np.flatnonzero(wc == k); C[:, w] = a[:, H.px.to_numpy()[w] - ch[k][0]]
        for k in set(wc) if two else (): a = np.load(glob.glob(f"y/**/c{k}_{m}.npz", recursive=True)[0])["y"]; w = np.flatnonzero(wc == k); C3[:, w] = a[:, H.px.to_numpy()[w] - ch[k][0]]
        t, p, r = X[..., 0], X[..., 1], X[..., 2]; g = lambda v, d, a, b: (v[:, d, a - HRS[0]] + v[:, d, b - HRS[0]]) / 2  # noqa: E731
        es = lambda x: .6108 * np.exp(17.27 * x / (x + 237.3))  # noqa: E731
        for n, j_ in enumerate(J):
            if j_.month != mo or j_.year != y: continue
            a, b = {8: (8, 8), 10: (10, 11), 12: (12, 12), 15: (15, 15)}[j_.hour]; d = j_.day - 1; tt, rr = g(t, d, a, b), g(r, d, a, b); pr = p[:, d, b - HRS[0]] + p[:, d, b - 1 - HRS[0]]; e = np.log(np.clip(rr, 1, 100) / 100) + 17.27 * tt / (tt + 237.3); td = 237.3 * e / (17.27 - e); lcl = U.z.to_numpy() + 125 * (tt - td)
            for k, s in enumerate(H.id):
                u = pos[s]; w = [(1 / max(x[1], 5), lcl[pos[x[0]]]) for x in near[s] if np.isfinite(lcl[pos[x[0]]])]; R.append((s, m, j_.hour, f"{j_:%Y%m%d%H}", C[n, k], C3[n, k], tt[u], rr[u], pr[u], sum(x * y_ for x, y_ in w) / sum(x for x, _ in w) if w else np.nan, len(w)))
    D = pd.DataFrame(R, columns="id ym hour time cls cls3 t rh rain base nb".split()).merge(H["id name lat lon z zpx rel5 px".split()], on="id"); D["vpd"] = es(D.t) * (1 - D.rh / 100); return D


def score():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import average_precision_score
    from scipy.stats import spearmanr
    rng = np.random.default_rng(0); A = table(); A["g"] = (A.lat // 2 * 1000 + A.lon // 2).astype(int); fuji = A.z > 3000; print("OUT rows", len(A), "sites", A.id.nunique(), "classes", A.cls.value_counts().to_dict()); D = A[~fuji & A.rh.notna() & A.t.notna() & A.rain.notna()]; see = D[D.cls <= 1].copy(); dry = see[see.rain == 0].copy(); Path("res").mkdir(exist_ok=True)
    def boot(f, d, key="g", n=10000):
        """f maps a frame of additive counts per group to a statistic."""
        s = d.groupby(key).sum(numeric_only=True); v = s.to_numpy(float); ix = rng.integers(0, len(v), (n, len(v))); x = [f(dict(zip(s.columns, v[k].sum(0)))) for k in ix]; return f(dict(zip(s.columns, v.sum(0)))), *np.nanquantile(x, [.025, .975])
    fm = lambda x, d=3: f"{x[0]:+.{d}f}（{x[1]:+.{d}f}〜{x[2]:+.{d}f}）"  # noqa: E731
    # question 1
    def fe(y, d):
        d = d.assign(y=d[y].astype(float), x=(d.cls == 1).astype(float)); a, b = d.id + d.ym.str[5:] + d.hour.astype(str), d.g.astype(str) + d.time
        for _ in range(30):
            for k in (a, b): d["y"] -= d.groupby(k).y.transform("mean"); d["x"] -= d.groupby(k).x.transform("mean")
        d["xy"], d["xx"] = d.x * d.y, d.x ** 2; return boot(lambda s: s["xy"] / s["xx"], d[["g", "xy", "xx"]])
    dry["r95"], dry["r98"] = 100. * (dry.rh >= 95), 100. * (dry.rh >= 98); Q1 = {n: fe(k, dry) for n, k in (("飽差（kPa）", "vpd"), ("気温（℃）", "t"), ("湿度（%）", "rh"), ("湿度95%以上（ポイント）", "r95"), ("湿度98%以上（ポイント）", "r98"))}; mv = dry.groupby("cls").vpd.mean(); q1 = Q1["飽差（kPa）"][2] < 0
    # question 2
    E = dry[dry.base.notna()].copy(); E["m"] = E.z - E.base; E["c"] = (E.cls == 1).astype(int); E["k"] = (E.m >= 0).astype(int)
    kap = lambda s, p: (lambda n, po, pe: (po - pe) / (1 - pe) if pe < 1 else np.nan)(s["n"], (s[p + "h"] + s["n"] - s[p + "f"] - s["y"]) / s["n"], ((s[p + "h"] + s[p + "f"]) * s["y"] + (s["n"] - s[p + "h"] - s[p + "f"]) * (s["n"] - s["y"])) / s["n"] ** 2)  # noqa: E731
    def rules(e, y):
        e = e.assign(y=y.astype(int), n=1); P = {"S0": e.c, "S1": e.k, "S2": e.c * e.k}
        for p, v in P.items(): e[p + "h"], e[p + "f"] = v * e.y, v * (1 - e.y)
        c = ["g", "y", "n", *(p + x for p in P for x in "hf")]; o = {p: boot(lambda s, p=p: kap(s, p), e[c], n=4000) for p in P}; o["d0"], o["d1"] = (boot(lambda s, p=p: kap(s, "S2") - kap(s, p), e[c], n=4000) for p in ("S0", "S1")); s = e[c].sum(); return o, {p: (s[p + "h"] / s.y, s[p + "f"] / (s[p + "h"] + s[p + "f"])) for p in P}, int(s.y), int(s.n)
    Rm, HF, ny, nn = rules(E, E.rh >= 98); up = E.groupby("id").rh.transform(lambda x: x.quantile(.995)) - 2; al = D[(D.cls <= 1) & D.base.notna()].copy(); al["m"] = al.z - al.base; al["c"] = (al.cls == 1).astype(int); al["k"] = (al.m >= 0).astype(int)
    alt = [("湿度95%以上", E, E.rh >= 95), ("地点ごとの上限−2", E, E.rh >= up), ("降水ありも含む、98%以上", al, al.rh >= 98), ("標高600 m以上", E[E.z >= 600], E[E.z >= 600].rh >= 98), ("谷（5 km内の最低点から150 m未満）", E[E.rel5 < 150], E[E.rel5 < 150].rh >= 98), ("斜面・尾根（150 m以上）", E[E.rel5 >= 150], E[E.rel5 >= 150].rh >= 98)] + [(f"{h}時台", E[E.hour == h], E[E.hour == h].rh >= 98) for h in (8, 10, 12, 15)]; AL = [(n, *rules(e, y)) for n, e, y in alt if y.sum() >= 10]
    y = (E.rh >= 98).to_numpy().astype(int); ms = np.clip(E.m, -2500, 1500).to_numpy() / 1000; base = np.column_stack([E.z / 1000, (E.z / 1000) ** 2, *[(E.ym.str[5:] == f"{m:02d}") for m in range(6, 11)], *[E.hour == h for h in (10, 12, 15)]]).astype(float); mg = np.column_stack([ms, ms ** 2, ms ** 3]); c = E.c.to_numpy()[:, None].astype(float); XX = {"M0": base, "M1": np.hstack([base, mg]), "M2": np.hstack([base, c]), "M3": np.hstack([base, mg, c, c * mg])}; P = {k: np.zeros(len(E)) for k in XX}; CU = {k: np.zeros(len(E), int) for k in XX}
    for tr, te in GroupKFold(8).split(base, y, E.g):
        for k, X in XX.items(): M = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000)).fit(X[tr], y[tr]); P[k][te] = M.predict_proba(X[te])[:, 1]; pt = M.predict_proba(X[tr])[:, 1]; CU[k][te] = P[k][te] >= np.quantile(pt, 1 - y[tr].mean())
    L = {k: -(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1))) for k, p in P.items()}; w = pd.DataFrame(dict(g=E.g.to_numpy(), n=1., **L)); LL = {k: float(v.mean()) for k, v in L.items()}; dl = {k: boot(lambda s, k=k: (s["M3"] - s[k]) / s[k] * 100, w) for k in ("M0", "M1", "M2")}; st = pd.DataFrame(dict(id=E.id.to_numpy(), name=E.name.to_numpy(), z=E.z.to_numpy(), rel5=E.rel5.to_numpy(), n=1, y=y, cloud=E.c.to_numpy(), contact=(E.c * E.k).to_numpy(), **P)).groupby(["id", "name", "z", "rel5"]).agg({"n": "sum", "y": "mean", "cloud": "mean", "contact": "mean", **{k: "mean" for k in P}}).reset_index(); s = st[st.n >= 200]; FR = {k: (float(spearmanr(s[k], s.y)[0]), float((s[k] - s.y).abs().mean() * 100) if k[0] == "M" else np.nan) for k in ("cloud", "contact", *P)}
    kp = {}
    for k in P: o = dict(n=len(y), y=y.sum(), xh=(CU[k] * y).sum(), xf=(CU[k] * (1 - y)).sum()); kp[k] = kap(o, "x")
    a = Rm["d0"][1] > 0 and Rm["d1"][1] > 0 and Rm["S2"][0] > .17; b = dl["M1"][2] < 0 and dl["M2"][2] < 0; cc = FR["M3"][0] >= .5 and FR["M3"][0] > FR["M0"][0]; yes = lambda x: "満たす" if x else "満たさない"  # noqa: E731
    nh = lambda o: "|".join(f"{o[p][0]:.3f}" for p in ("S0", "S1", "S2"))  # noqa: E731
    md = ["# 植物が受ける霧：山の湿度計による検証", "", "手順：docs/PLANT_FOG_PLAN.md", "", f"2024〜2026年5〜10月。山の地点 {D.id.nunique()}（標高{D.z.min():.0f}〜{D.z.max():.0f} m、500 m以上 {D[D.z >= 500].id.nunique()}、1,000 m以上 {D[D.z >= 1000].id.nunique()}）。kiriが地表まで見通せた無降水の時刻 {len(dry):,}。上空の雲で見えない時刻は {100 * (D.cls == 2).mean():.0f}%。", "", "## 問い1：低い雲の下では、近くの晴れた地点より乾きが弱いか", "", "|無降水のとき|低い雲−晴れ（同じ地点・月・時刻、同じ日時の近くの地点と比較）|", "|---|---|"] + [f"|{n}|{fm(x, 2)}|" for n, x in Q1.items()] + ["", f"単純な平均の飽差：晴れ {mv.get(0, np.nan):.2f} kPa、低い雲 {mv.get(1, np.nan):.2f} kPa。→ **{'合格' if q1 else '不合格'}**", "", f"## 問い2：斜面が雲の中（無降水・湿度98%以上）の時刻（{ny:,}/{nn:,}）", "", "|規則（調整なし）|κ（95%区間）|当たり|空振り|", "|---|---|---:|---:|"] + [f"|{n}|{fm(Rm[p])}|{HF[p][0]:.2f}|{HF[p][1]:.2f}|" for p, n in (("S0", "S0 低い雲がある"), ("S1", "S1 標高≧雲底"), ("S2", "S2 両方"))] + [f"|S2−S0|{fm(Rm['d0'])}|||", f"|S2−S1|{fm(Rm['d1'])}|||", "", "|統計モデル（別の地域で採点）|対数損失|平均適合率|κ|地点の頻度：順位相関|平均絶対誤差（ポイント）|", "|---|---:|---:|---:|---:|---:|"] + [f"|{n}|{LL[k]:.4f}|{average_precision_score(y, P[k]):.3f}|{kp[k]:.3f}|{FR[k][0]:.2f}|{FR[k][1]:.1f}|" for k, n in (("M0", "M0 標高・月・時刻"), ("M1", "M1 ＋雲底"), ("M2", "M2 M0＋低い雲"), ("M3", "M3 すべて"))]
    md += ["", "M3の対数損失の変化（%）：" + "、".join(f"対{k} {fm(v, 1)}" for k, v in dl.items()), "", f"地点の頻度との順位相関（{len(s)}地点）：低い雲だけ {FR['cloud'][0]:.2f}、規則S2 {FR['contact'][0]:.2f}", "", "## 地図に進む条件", "", f"- (a) 規則：{yes(a)}", f"- (b) 統計モデル：{yes(b)}", f"- (c) 地点の頻度：{yes(cc)}", "", f"→ **{'地図に進む' if a and b and cc else '一部だけ満たす' if a or b or cc else '地図に進まない'}**", "", "## 副次", "", "|条件|件数|κ S0|S1|S2|", "|---|---:|---:|---:|---:|"] + [f"|{n}|{k:,}/{t:,}|{nh(o)}|" for n, o, _, k, t in AL]
    st.round(4).to_csv("res/sites.csv", index=False); json.dump(dict(a=bool(a), b=bool(b), c=bool(cc), q1=bool(q1)), open("res/decision.json", "w")); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


def twoway(d, a, b, cols):
    d = d.copy()
    for _ in range(40):
        for k in (a, b):
            for c in cols: d[c] -= d.groupby(k)[c].transform("mean")
    return d


def follow():
    """Does the map tell dryness beyond elevation (test A), and does V1.3 place clouds better at the ground than V1.2 (test B)?"""
    import rasterio as rio
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); A = table(); A["g"] = (A.lat // 2 * 1000 + A.lon // 2).astype(int); A = A[(A.z < 3000) & A.vpd.notna() & (A.rain == 0)].copy(); A["bt"] = A.g.astype(str) + A.time; A["sm"] = A.id + A.ym.str[5:] + A.hour.astype(str); fm = lambda x, d=3: f"{x[0]:+.{d}f}（{x[1]:+.{d}f}〜{x[2]:+.{d}f}）"  # noqa: E731
    def boot(f, d, n=10000): s = d.groupby("g").sum(numeric_only=True); v = s.to_numpy(float); ix = rng.integers(0, len(v), (n, len(v))); x = [f(dict(zip(s.columns, v[k].sum(0)))) for k in ix]; return f(dict(zip(s.columns, v.sum(0)))), *np.nanquantile(x, [.025, .975])
    # test A: station effects inside blocks
    F = {v: next(Path(p).rglob("kiri_slope_cloud_v0_japan_500m.tif")) for v, p in (("V1.3", "rel3"), ("V1.2", "rel2"))}; S = A.drop_duplicates("id")["id name g z rel5 px".split()].set_index("id")
    for v, f in F.items():
        with rio.open(f) as r: b = r.read(1).astype(np.float32); S[v] = np.where(b < 65535, b * 1e-2, np.nan)[q["i"][S.px], q["j"][S.px]]           # percent
    w = A.groupby("bt").id.transform("nunique") >= 2; X = A[w].copy(); al = pd.Series(0., index=S.index); y = X.vpd.astype(float); t = y.groupby(X.bt).transform("mean")
    for _ in range(300): al = (y - t).groupby(X.id).mean(); al -= al.groupby(S.g.reindex(al.index)).transform("mean"); t = (y - X.id.map(al)).groupby(X.bt).transform("mean")
    S["dry"] = al; S["n"] = X.groupby("id").size(); E = S[S.dry.notna() & (S.n >= 300) & S["V1.3"].notna() & S["V1.2"].notna()].copy(); E = E[E.groupby("g").z.transform("size") >= 2]; E["z"] /= 100
    def testA(v, e=None):
        e = E if e is None else e; d = pd.DataFrame(dict(g=e.g, y=e.dry, z=e.z, f=e[v] / 10)); d[["y", "z", "f"]] -= d.groupby("g")[["y", "z", "f"]].transform("mean"); m = d.assign(zz=d.z ** 2, ff=d.f ** 2, zf=d.z * d.f, zy=d.z * d.y, fy=d.f * d.y); be = boot(lambda s: (s["zz"] * s["fy"] - s["zf"] * s["zy"]) / (s["zz"] * s["ff"] - s["zf"] ** 2), m[["g", "zz", "ff", "zf", "zy", "fy"]]); o = []
        for g in d.g.unique(): tr, te = d[d.g != g], d[d.g == g]; o += [(g, float(((te.y - te[c].to_numpy() @ np.linalg.lstsq(tr[c].to_numpy(), tr.y.to_numpy(), rcond=None)[0]) ** 2).sum()), k, len(te)) for k, c in (("z", ["z"]), ("zf", ["z", "f"]))]
        O = pd.DataFrame(o, columns="g sse k n".split()).pivot(index="g", columns="k", values="sse").reset_index(); O["n"] = d.groupby("g").size().reindex(O.g).to_numpy(); de = boot(lambda s: (np.sqrt(s["zf"] / s["z"]) - 1) * 100, O); r = d.f - d.z * (d.z @ d.f) / (d.z @ d.z), d.y - d.z * (d.z @ d.y) / (d.z @ d.z); return be, float(np.sqrt(O.z.sum() / O.n.sum())), float(np.sqrt(O.zf.sum() / O.n.sum())), de, float(np.corrcoef(*r)[0, 1]), len(d), d.g.nunique()
    TA = {v: testA(v) for v in ("V1.3", "V1.2")}; a = TA["V1.3"]; okA = a[0][2] < 0 and a[2] < a[1]
    # test B: the same rows, both versions
    B = A[(A.cls <= 1) & (A.cls3 <= 1)].copy(); B["y"], B["x2"], B["x3"] = B.vpd.astype(float), (B.cls == 1).astype(float), (B.cls3 == 1).astype(float); W = twoway(B, "sm", "bt", ["y", "x2", "x3"])
    for k in ("x2", "x3"): W[k + "y"], W[k + k] = W[k] * W.y, W[k] ** 2
    c = ["g", "x2y", "x2x2", "x3y", "x3x3"]; TB = [boot(lambda s, k=k: s[k + "y"] / s[k + k], W[c]) for k in ("x2", "x3")] + [boot(lambda s: s["x3y"] / s["x3x3"] - s["x2y"] / s["x2x2"], W[c])]; okB = TB[2][2] < 0
    def sub(m, k="x3"): e = B[m]; w_ = twoway(e, "sm", "bt", ["y", k]); w_["a"], w_["b"] = w_[k] * w_.y, w_[k] ** 2; return boot(lambda s: s["a"] / s["b"], w_[["g", "a", "b"]], 3000), len(e), float(e.y[e[k] == 0].mean())
    SB = [(f"{n}", *sub(m)) for n, m in [(h, B.hour == k) for h, k in (("8:00", 8), ("10:30", 10), ("12:00", 12), ("15:00", 15))] + [(f"{k}月", B.ym.str[5:] == f"{k:02d}") for k in range(5, 11)] + [("谷（5 km内の最低点から150 m未満）", B.rel5 < 150), ("斜面・尾根（150 m以上）", B.rel5 >= 150), ("標高800 m以上", B.z >= 800)]]
    md = ["# 植物が受ける霧：地図は標高を超えて乾きを表すか", "", "手順：docs/PLANT_FOG_PLAN.md の「追加の検定」", "", "## 検定A：地図の値と、地点の乾きの偏り（区画の中の差、無降水のすべての時刻）", "", "|地図|地点/区画|低い雲の頻度10ポイントあたりの飽差（kPa、標高を入れた上で）|標高を除いた相関|取り置いた区画の誤差：標高だけ|標高＋地図|誤差の変化（%）|", "|---|---|---|---:|---:|---:|---|"] + [f"|{v}|{x[5]}/{x[6]}|{fm(x[0])}|{x[4]:.2f}|{x[1]:.3f}|{x[2]:.3f}|{fm(x[3], 1)}|" for v, x in TA.items()] + ["", f"→ **{'合格' if okA else '不合格'}**", "", f"## 検定B：雲の位置は地上でも正しいか（{len(B):,}時刻、低い雲−晴れの飽差、kPa）", "", "|V1.2|V1.3|V1.3−V1.2|", "|---|---|---|", f"|{fm(TB[0])}|{fm(TB[1])}|{fm(TB[2])}|", "", f"→ **{'合格' if okB else '不合格'}**", "", "## 記述：飽差の低下（V1.3、低い雲−晴れ）", "", "|条件|時刻数|晴れの平均飽差|低下（kPa）|", "|---|---:|---:|---|"] + [f"|{n}|{k:,}|{m_:.2f}|{fm(x)}|" for n, x, k, m_ in SB]
    # after the fact: the contact question from 10:30 on
    e = A[(A.cls3 <= 1) & (A.hour >= 10) & A.base.notna()].copy(); e["y"], e["c"], e["k"] = (e.rh >= 98).astype(int), (e.cls3 == 1).astype(int), (e.z >= e.base).astype(int); kap = lambda p, y_: (lambda po, pe: (po - pe) / (1 - pe))(float((p == y_).mean()), float(p.mean() * y_.mean() + (1 - p.mean()) * (1 - y_.mean())))  # noqa: E731
    md += ["", f"10:30以降だけの問い2（結果1を見た後の確認、{int(e.y.sum()):,}/{len(e):,}）：κは 雲だけ {kap(e.c, e.y):.3f}、雲底だけ {kap(e.k, e.y):.3f}、両方 {kap(e.c * e.k, e.y):.3f}"]
    Path("res").mkdir(exist_ok=True); E.drop(columns="px").round(4).to_csv("res/station_dryness.csv"); json.dump(dict(A=bool(okA), B=bool(okB), hour={n: x[0] for n, x, *_ in SB}), open("res/follow.json", "w")); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


def near():
    """Test C: close pairs of stations, and what the map adds to public cloud and climate layers."""
    import rasterio as rio, fog_freq as ff, stewartia_climate as cl
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); A = table(); A["g"] = (A.lat // 2 * 1000 + A.lon // 2).astype(int); A = A[(A.z < 3000) & A.vpd.notna() & (A.rain == 0)]; S = A.drop_duplicates("id")["id name g lat lon z px".split()].set_index("id"); fm = lambda x, d=3: f"{x[0]:+.{d}f}（{x[1]:+.{d}f}〜{x[2]:+.{d}f}）"  # noqa: E731
    def boot(f, d, n=10000): s = d.groupby("g").sum(numeric_only=True); v = s.to_numpy(float); ix = rng.integers(0, len(v), (n, len(v))); x = [f(dict(zip(s.columns, v[k].sum(0)))) for k in ix]; return f(dict(zip(s.columns, v.sum(0)))), *np.nanquantile(x, [.025, .975])
    with rio.open(next(Path("rel3").rglob("kiri_slope_cloud_v0_japan_500m.tif"))) as r: b = r.read(1).astype(np.float32); S["kiri"] = np.where(b < 65535, b * 1e-3, np.nan)[q["i"][S.px], q["j"][S.px]]          # per 10 points
    V = A.pivot_table(index="time", columns="id", values="vpd"); R = []; I = list(S.index)
    for a in range(len(I)):
        for b_ in range(a + 1, len(I)):
            x, y = S.loc[I[a]], S.loc[I[b_]]; d = float(dist(x.lat, x.lon, y.lat, y.lon))
            if d > 40: continue
            k = V[I[a]].notna() & V[I[b_]].notna()
            if k.sum() >= 300: R.append(dict(g=x.g, d=d, n=int(k.sum()), dy=float((V[I[a]] - V[I[b_]])[k].mean()), dz=(x.z - y.z) / 100, df=x.kiri - y.kiri))
    P = pd.DataFrame(R).dropna()
    def pr(e): m = e.assign(zz=e.dz ** 2, ff=e.df ** 2, zf=e.dz * e.df, zy=e.dz * e.dy, fy=e.df * e.dy)["g zz ff zf zy fy".split()]; return boot(lambda s: (s["zz"] * s["fy"] - s["zf"] * s["zy"]) / (s["zz"] * s["ff"] - s["zf"] ** 2), m), len(e), len(set(e.g)), float(e.df.abs().median() * 10)
    C1 = {k: pr(P[P.d <= k]) for k in (40, 20)}
    S["modis"] = ff.earthenv(S.lon.to_numpy(), S.lat.to_numpy())[1] * 10; lo, la = S.lon.to_numpy(), S.lat.to_numpy(); G = {v: np.stack([cl.to_units(v, *cl.fetch_sample(f"{v}/CHELSA_{v}_{m:02d}_1981-2010_V.2.1.tif", lo, la)) for m in range(5, 11)]) for v in ("tas", "hurs", "pr")}; print("OUT medians", {k: float(np.nanmedian(v)) for k, v in G.items()}); S["cvpd"] = (.6108 * np.exp(17.27 * G["tas"] / (G["tas"] + 237.3)) * (1 - G["hurs"] / 100)).mean(0); S["cpr"] = G["pr"].mean(0) / 100
    D = pd.read_csv("dry.csv").set_index("id"); S["dry"] = D.dry; E = S.dropna(subset="dry kiri modis cvpd cpr".split()).copy(); E["z"] /= 100; E = E[E.groupby("g").z.transform("size") >= 2]; c = "dry z kiri modis cvpd cpr".split(); E[c] -= E.groupby("g")[c].transform("mean")
    MM = {"標高": ["z"], "標高＋MODISの雲": ["z", "modis"], "標高＋CHELSAの飽差・降水": ["z", "cvpd", "cpr"], "標高＋kiri": ["z", "kiri"], "標高＋公開データすべて": ["z", "modis", "cvpd", "cpr"], "標高＋公開データすべて＋kiri": ["z", "modis", "cvpd", "cpr", "kiri"]}; O = {}
    for n, c in MM.items(): O[n] = pd.Series({g: float(((lambda te, w: te.dry - te[c].to_numpy() @ w)(E[E.g == g], np.linalg.lstsq(E[E.g != g][c].to_numpy(), E[E.g != g].dry.to_numpy(), rcond=None)[0]) ** 2).sum()) for g in E.g.unique()})
    O = pd.DataFrame(O); W = pd.DataFrame(dict(g=O.index, a=O["標高＋公開データすべて"].to_numpy(), b=O["標高＋公開データすべて＋kiri"].to_numpy())); de = boot(lambda s: (np.sqrt(s["b"] / s["a"]) - 1) * 100, W); full = np.linalg.lstsq(E[MM["標高＋公開データすべて＋kiri"]].to_numpy(), E.dry.to_numpy(), rcond=None)[0][-1]; o1, o2 = C1[40][0][2] < 0, de[2] < 0
    md = ["# 検定C：近い地点どうしと、公開データに足す価値", "", "手順：docs/PLANT_FOG_PLAN.md の「頑健性の検定C」", "", "## C1 近い地点どうし", "", "|距離|組/区画|頻度の差の中央値（ポイント）|頻度10ポイントあたりの飽差（kPa、標高差を入れた上で）|", "|---|---|---:|---|"] + [f"|{k} km以内|{x[1]}/{x[2]}|{x[3]:.1f}|{fm(x[0])}|" for k, x in C1.items()] + ["", f"→ **{'合格' if o1 else '不合格'}**", "", f"## C2 公開データとの比較（{len(E)}地点、{E.g.nunique()}区画、取り置いた区画の誤差、kPa）", "", "|モデル|誤差|標高だけとの差（%）|", "|---|---:|---:|"] + [f"|{n}|{np.sqrt(O[n].sum() / len(E)):.4f}|{100 * (np.sqrt(O[n].sum() / O['標高'].sum()) - 1):+.1f}|" for n in MM] + ["", f"公開データすべてにkiriを足したときの誤差の変化：{fm(de, 1)}%。kiriの係数 {full:+.3f} kPa/10ポイント。→ **{'合格' if o2 else '不合格'}**"]
    Path("res").mkdir(exist_ok=True); P.round(4).to_csv("res/pairs.csv", index=False); json.dump(dict(C1=bool(o1), C2=bool(o2)), open("res/near.json", "w")); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": {"fetch": fetch, "score": score, "follow": follow, "near": near}[sys.argv[1]]()
