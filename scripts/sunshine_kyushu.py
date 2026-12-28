"""Sunshine normals (1991-2020) of Kyushu as an independent check of the low-cloud maps (docs/KYUSHU2_PLAN.md, E2). fetch | score. Station values stay out of Git."""
import glob, io, json, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
U = "https://www.data.jma.go.jp/obd/stats/etrn/"; PREC = {82: "Fukuoka", 83: "Oita", 84: "Nagasaki", 85: "Saga", 86: "Kumamoto", 87: "Miyazaki", 88: "Kagoshima"}


def get(p):
    import requests
    for k in range(4):
        time.sleep(12)
        try:
            r = requests.get(U + p, timeout=60, headers={"User-Agent": "kiri research (github.com/zuizui0223/kiri)"}); r.encoding = "utf-8"
            if r.ok: return r.text
        except requests.RequestException as e: print("OUT", str(e)[:80])
        time.sleep(30 * (k + 1))
    return ""


def fetch():
    S = []
    for p in PREC:
        h = get(f"select/prefecture.php?prec_no={p}")
        for x in set(re.findall(r"viewPoint\(([^)]*)\)", h)):
            v = [y.strip().strip("'") for y in x.split(",")]
            if len(v) >= 13 and re.fullmatch(r'\d+', v[4]): S.append(dict(prec=p, typ=v[0], no=v[1], name=v[2], lat=float(v[4]) + float(v[5]) / 60, lon=float(v[6]) + float(v[7]) / 60, z=float(v[8]), sun=v[12], tem=v[11], end=v[-6:]))
    S = pd.DataFrame(S); print("OUT stations listed", len(S), "with sunshine flag", int((S.sun == "1").sum()), "example fields", S.columns.tolist())
    S = S[((S.sun == "1") | (S.tem == "1")) & S.lat.between(30, 34) & S.lon.between(129, 132.2)].drop_duplicates("no"); print("OUT flags", S.groupby(["typ", "sun", "tem"]).size().to_dict()); print("OUT in Kyushu", len(S), "400 m or higher", int((S.z >= 400).sum())); Path("sun/h").mkdir(parents=True, exist_ok=True); S.drop(columns="end").to_csv("sun/list.csv", index=False)
    for i, x in S.iterrows(): Path(f"sun/h/{x.no}.html").write_text(get(f"view/nml_{'sfc' if x.typ == 's' else 'amd'}_ym.php?prec_no={x.prec}&block_no={x.no}&year=&month=&day=&view="))
    print("OUT pages", len(list(Path("sun/h").glob("*.html"))), "empty", sum(f.stat().st_size < 3000 for f in Path("sun/h").glob("*.html")))


def parse():
    """Monthly sunshine normals from the saved pages."""
    S = pd.read_csv("sun/list.csv", dtype=dict(no=str)); R = []; first = True
    for no in S.no:
        h = Path(f"sun/h/{no}.html").read_text(); v = [np.nan] * 12
        try: T = pd.read_html(io.StringIO(h), flavor="lxml")
        except ValueError: T = []
        for t in T:
            c = [k for k, n in enumerate(t.columns.to_flat_index()) if "日照時間" in str(n)]; r = t.iloc[:, 0].astype(str).str.extract(r"^(\d+)月")[0] if len(t) else None
            if c and r is not None and r.notna().sum() >= 12:
                if first: print("OUT columns", [str(n)[:60] for n in t.columns.to_flat_index()]); first = False
                w = pd.to_numeric(t.iloc[:, c[0]].astype(str).str.replace(r"[^0-9.]", "", regex=True), errors="coerce"); v = [float(w[r == str(k)].iloc[0]) for k in range(1, 13)]; break
        R.append(v)
    if first and len(S): T = pd.read_html(io.StringIO(Path(f"sun/h/{S.no.iloc[0]}.html").read_text()), flavor="lxml"); print("OUT no table recognised;", [(t.shape, [str(n)[:50] for n in t.columns.to_flat_index()][:12]) for t in T][:6])
    for k in range(12): S[f"s{k + 1}"] = [r[k] for r in R]
    S.to_csv("sun/sun.csv", index=False); print("OUT stations", len(S), "with all twelve months", int(S[[f"s{k}" for k in range(1, 13)]].notna().all(axis=1).sum()), "400 m or higher with values", int(((S.z >= 400) & S.s7.notna()).sum()), "mean May-October hours a month %.0f" % np.nanmean(S[[f"s{k}" for k in range(5, 11)]]))


def daylength(lat, m):
    d = pd.date_range(f"2001-{m:02d}-01", periods=31); d = d[d.month == m].dayofyear.to_numpy(); de = np.radians(23.44) * np.sin(2 * np.pi * (d - 80.5) / 365.25); return (2 / 15 * np.degrees(np.arccos(np.clip(-np.tan(np.radians(lat))[:, None] * np.tan(de) - np.sin(np.radians(.833)) / np.cos(np.radians(lat))[:, None] / np.cos(de), -1, 1)))).sum(1)


def score():
    parse()
    import rasterio as rio, slope_japan as sj, kyushu_month as km, earthenv_direct as ed
    rng = np.random.default_rng(0); S = pd.read_csv("sun/sun.csv"); MS = range(5, 11); S = S[S[[f"s{m}" for m in MS]].notna().all(axis=1)].reset_index(drop=True); P = S[["lat", "lon"]].to_numpy(); F = np.stack([S[f"s{m}"] / daylength(S.lat.to_numpy(), m) for m in MS], 1); q = np.load("p/px.npz"); zz = km.full(q["z"], q); zz0 = np.nan_to_num(zz)
    def rd(f, n):
        with rio.open(f"z17/{f}") as r: a = r.read(r.descriptions.index(n) + 1); return np.where(a == 65535, np.nan, a * 1e-4).astype(np.float32)
    T = "kiri_slope_cloud_500m_total_estimate.tif"; sam = lambda x: km.sample(x, P); warm, high, cor = (sam(rd("kiri_slope_cloud_500m.tif", n)) for n in ("warm", "warm_high", "warm_corrected")); v7 = sam(rd(T, "total_low_cloud_estimate")); zp = sam(zz); v6 = np.clip(warm + high * (.57 + .107 * np.clip(zp / 1000, 0, 2)), 0, 1); M7 = np.stack([sam(rd("kiri_slope_cloud_500m_total_by_month.tif", f"total_{n}")) for n in km.MN], 1); E, t = ed.ee(); EM = np.stack([ed.at(e, t, S.lon, S.lat) for e in E], 1); _, Hm = km.monthly(); HM = np.stack([sam(km.full(x, q)) for x in Hm], 1)
    hz = []                                                                              # mean of the horizon angles to the east and to the west (degrees), sectors +-30 degrees, 1-15 km
    for a, o, z in zip(S.lat, S.lon, S.z):
        i, j = (sj.N - a) / sj.D - .5, (o - sj.W) / sj.D - .5; g = []
        for s in (1, -1):
            for th in np.radians(np.arange(-30, 31, 10)): r = np.arange(1, 15.1, .5); ii, jj = np.round(i - r * np.sin(th) / 111.2 / sj.D).astype(int), np.round(j + s * r * np.cos(th) / (111.2 * np.cos(np.radians(a))) / sj.D).astype(int); g.append(max(0, np.degrees(np.arctan((zz0[ii, jj] - z) / (r * 1000))).max()))
        hz.append(np.mean(g))
    hz = np.array(hz); ok = np.isfinite(warm + high + v7 + EM.sum(1) + M7.sum(1) + HM.sum(1)); z = S.z.to_numpy() / 1000; one = np.ones(len(S)); D = km.km(P, P); y = F.mean(1); C = np.stack([one, z, S.lat - 32, hz], 1); X = {"雲なし": None, "EarthEnv": EM.mean(1), "kiri `warm`": warm, "kiri `warm`＋隠れた割合": warm + high, "kiri 総量 V1.6": v6, "kiri 総量 V1.7": v7}
    def loo(A, y): p = np.full(len(y), np.nan); [p.__setitem__(i, A[i] @ np.linalg.lstsq(A[ok & (D[i] >= 40)], y[ok & (D[i] >= 40)], rcond=None)[0]) for i in np.flatnonzero(ok)]; return p
    box = np.array([f"{int(a * 2)}_{int(b * 2)}" for a, b in P]); ub = np.unique(box[ok]); pc = lambda a, b, A: float(np.corrcoef(a[ok] - A[ok] @ np.linalg.lstsq(A[ok], a[ok], rcond=None)[0], b[ok] - A[ok] @ np.linalg.lstsq(A[ok], b[ok], rcond=None)[0])[0, 1])  # noqa: E731
    def boot(e, n=10000): s_, c = np.array([e[ok & (box == b)].sum() for b in ub]), np.array([(ok & (box == b)).sum() for b in ub]); i = rng.integers(0, len(ub), (n, len(ub))); v = s_[i].sum(1) / c[i].sum(1); return float(np.nanmean(e[ok])), *np.quantile(v, [.025, .975])
    hi = z >= .4; o = ["# 日照時間の平年値による、九州の地図の確かめ（記述）", "", "手順：docs/KYUSHU2_PLAN.md のE2。地図作りには使っていない観測。", "", f"九州の地点 {int(ok.sum())}（標高200〜400 m {int((ok & (z >= .2) & ~hi).sum())}、400 m以上 {int((ok & hi).sum())}）。5〜10月の日照率の平均 {100 * y[ok].mean():.0f}%", "", "## E2a. 場所の違い（5〜10月）", "", "|足す雲|抜いた予測の誤差（日照率、ポイント）|標高400 m以上|標高・緯度・地平線を引いた相関|", "|---|---:|---:|---:|"]; e = {}
    for n, x in X.items(): p = loo(C if x is None else np.column_stack([C, x]), y); e[n] = 100 * abs(p - y); o.append(f"|{n}|{np.nanmean(e[n][ok]):.2f}|{np.nanmean(e[n][ok & hi]):.2f}|{'—' if x is None else format(pc(y, x, C), '+.2f')}|")
    o += [""] + [f"- {a} − {b}：{(lambda d: f'{d[0]:+.2f}（{d[1]:+.2f}〜{d[2]:+.2f}）')(boot(e[a] - e[b]))}" for a, b in (("kiri 総量 V1.7", "雲なし"), ("kiri 総量 V1.7", "EarthEnv"), ("kiri 総量 V1.7", "kiri 総量 V1.6"), ("kiri `warm`", "EarthEnv"))]
    A = F - F[ok].mean(0); an = lambda x: x - x[ok].mean(0); o += ["", "## E2b. 月ごと（各月の九州の平均からの偏り）", "", "|雲|" + "|".join(f"{m}月" for m in MS) + "|6か月をまとめて|季節変化の場所による違い*|", "|---|" + "---:|" * 8]; se = A - A.mean(1, keepdims=True)
    for n, x in (("EarthEnv 月別", EM), ("kiri V1.7 月別", M7), ("kiri V1.7 5〜10月", np.repeat(v7[:, None], 6, 1))): B = an(x); sb = B - B.mean(1, keepdims=True); cc = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if np.ptp(b) > 1e-9 else np.nan; o.append(f"|{n}|" + "|".join(f"{cc(A[ok, k], B[ok, k]):+.2f}" for k in range(6)) + f"|{cc(A[ok], B[ok]):+.2f}|{cc(se[ok], sb[ok]):+.2f}|")  # noqa: E731
    o += ["", "相関（負なら、雲の多い所ほど日照が少ない）。＊地点ごとの6か月の平均も引いた値。", "", "## E2c. 山での量のずれ", "", "低地（200 m未満）で決めた式から、標高400 m以上の総量のずれを逆算（正なら、地図の総量が多すぎる）。", "", "|月|低地での式の誤差（日照率、ポイント）|200〜400 m|400 m以上（95%区間）|", "|---|---:|---:|---|"]; lo = ok & (z < .2); G = []
    for k, m in enumerate([*MS, 0]):
        yy, tt, hh = (F[:, k], M7[:, k], HM[:, k]) if m else (y, v7, high); B = np.stack([one, tt, hh, hz], 1); c = np.linalg.lstsq(B[lo], yy[lo], rcond=None)[0]; r = yy - B @ c; d = -r / c[1] * 100 * -1 if c[1] < 0 else np.full(len(r), np.nan); d = 100 * r / -c[1]; mm = ok & hi; b = rng.choice(d[mm], (10000, mm.sum())).mean(1); md_ = ok & (z >= .2) & ~hi; o.append(f"|{f'{m}月' if m else '5〜10月'}|{100 * abs(r[lo]).mean():.2f}|{d[md_].mean():+.1f}|{d[mm].mean():+.1f}（{np.quantile(b, .025):+.1f}〜{np.quantile(b, .975):+.1f}）|"); G.append(c)
    o += ["", f"5〜10月の低地の式：日照率 ＝ {G[-1][0]:.2f} {G[-1][1]:+.2f}×総量 {G[-1][2]:+.2f}×隠れた割合 {G[-1][3]:+.4f}×地平線（度）"]; Path("res").mkdir(exist_ok=True); Path("res/README_sunshine.md").write_text("\n".join(o) + "\n"); print("\n".join(o))



def horizon(S, zz0):
    """Mean horizon angle to the east and to the west (degrees), sectors +-30 degrees, 1-15 km, 500 m elevations."""
    import slope_japan as sj
    hz = []
    for a, o, z in zip(S.lat, S.lon, S.z):
        i, j = (sj.N - a) / sj.D - .5, (o - sj.W) / sj.D - .5; g = []
        for s in (1, -1):
            for th in np.radians(np.arange(-30, 31, 10)): r = np.arange(1, 15.1, .5); ii, jj = np.round(i - r * np.sin(th) / 111.2 / sj.D).astype(int), np.round(j + s * r * np.cos(th) / (111.2 * np.cos(np.radians(a))) / sj.D).astype(int); g.append(max(0, np.degrees(np.arctan((zz0[ii, jj] - z) / (r * 1000))).max()))
        hz.append(np.mean(g))
    return np.array(hz)


def inputs():
    import rasterio as rio, kyushu_month as km
    S = pd.read_csv("sun/sun.csv", dtype=dict(no=str)); MS = range(5, 11); S = S[S[[f"s{m}" for m in MS]].notna().all(axis=1)].reset_index(drop=True); F = np.stack([S[f"s{m}"] / daylength(S.lat.to_numpy(), m) for m in MS], 1); q = np.load("p/px.npz"); zz = km.full(q["z"], q); hz = horizon(S, np.nan_to_num(zz)); P = S[["lat", "lon"]].to_numpy()
    with rio.open("z17/kiri_slope_cloud_500m_total_by_month.tif") as r: M = [np.where((x := r.read(k)) == 65535, np.nan, x * 1e-4).astype(np.float32) for k in range(1, 7)]
    _, Hm = km.monthly(); Hm = [km.full(x, q) for x in Hm]; M7, HM = (np.stack([km.sample(x, P) for x in X], 1) for X in (M, Hm)); k = np.isfinite(M7.sum(1) + HM.sum(1)); return S[k].reset_index(drop=True), F[k], hz[k], P[k], M7[k], HM[k], M, zz, q


def e3():
    """Kyushu maps corrected with the total low cloud derived from sunshine normals."""
    import kyushu_month as km, kyushu_budget as kb
    rng = np.random.default_rng(0); S, F, hz, P, M7, HM, M, zz, q = inputs(); s, a = kb.stations(); s = s[s.ky].reset_index(drop=True); t = a[a.h.isin([9, 15])].pivot_table(index="STATION", columns="m", values="mean").reindex(s.STATION)[list(range(5, 11))].to_numpy(); Q = s[["lat", "lon"]].to_numpy(); D = km.km(P, Q); near = D.argmin(1); co = np.flatnonzero((D.min(1) <= 5) & (abs(S.z.to_numpy() - s.z.to_numpy()[near]) <= 100) & np.isfinite(t[near]).all(1)); n6 = np.tile(np.arange(6), len(co)); st = np.repeat(np.arange(len(co)), 6); X = np.column_stack([np.eye(6)[n6], t[near[co]].ravel(), HM[co].ravel(), np.repeat(hz[co], 6)]); y = F[co].ravel()
    def inv(c, F_, H_, h_): return (F_ - c[:6] - c[7] * H_ - c[8] * h_[:, None]) / c[6]
    lo = np.stack([inv(np.linalg.lstsq(X[st != k], y[st != k], rcond=None)[0], F[co[k:k + 1]], HM[co[k:k + 1]], hz[co[k:k + 1]])[0] for k in range(len(co))]); e1 = 100 * (lo - t[near[co]]); ok1 = abs(e1).mean() <= 3; c = np.linalg.lstsq(X, y, rcond=None)[0]; o = ["# 日照時間の平年値で、九州の量を細かく直す（E3）", "", "手順：docs/KYUSHU2_PLAN.md のE3", "", f"日照の平年値がある九州の地点 {len(S)}（標高300 m以上 {int((S.z >= 300).sum())}、400 m以上 {int((S.z >= 400).sum())}）、目視と両方ある地点 {len(co)}", "", f"## 換算の式：日照率 ＝ a月 {c[6]:+.2f}×総量 {c[7]:+.2f}×隠れた割合 {c[8]:+.4f}×地平線", "", f"地点を抜いて逆算した総量の誤差：{abs(e1).mean():.2f}ポイント（ずれ {e1.mean():+.2f}、5〜10月の平均では {abs(e1.mean(1)).mean():.2f}）→ {'使う' if ok1 else 'ここでやめる'}", ""]; res = dict(conv=bool(ok1), ok=False)
    T = inv(c, F, HM, hz); am = np.ones(len(S), bool); am[co] = False; z = S.z.to_numpy() / 1000; R = T - M7; DD = km.km(P, P)
    def pred(tz, tD, src, L, k, el):                                                    # residual at targets from the source stations, optional term proportional to elevation
        r = R[src]; b = np.zeros(6)
        if el: A = np.column_stack([np.ones(len(src)), z[src]]); b = np.linalg.lstsq(A, r, rcond=None)[0][1]
        w = np.exp(-tD[:, src] ** 2 / 2 / L ** 2) * (tD[:, src] >= ex); r = r - z[src][:, None] * b; return tz[:, None] * b + (w @ r) / (w.sum(1)[:, None] + k)
    ex = 15; cf = [(L, k, el) for L in (25, 40, 60) for k in (1, 3) for el in (0, 1)]; al = np.arange(len(S)); PR = {g: M7 + pred(z, DD, al, *g) for g in cf}; Er = {g: 100 * abs(np.clip(p, 0, 1) - T).mean(1) for g, p in PR.items()}; e0 = 100 * abs(M7 - T).mean(1); north = S.lat.to_numpy() >= 32.4; new = np.zeros((len(S), 6)); ch = {}
    for te in (north, ~north): g = min(cf, key=lambda g: Er[g][am & ~te].mean()); ch["北" if te is north else "南"] = g; new[te] = np.clip(PR[g], 0, 1)[te]
    e2 = 100 * abs(new - T).mean(1); box = np.array([f"{int(a * 2)}_{int(b * 2)}" for a, b in P]); d = (e2 - e0)[am]; ub = np.unique(box[am]); S_, N_ = np.array([d[box[am] == b].sum() for b in ub]), np.array([(box[am] == b).sum() for b in ub]); i = rng.integers(0, len(ub), (10000, len(ub))); ci = np.quantile(S_[i].sum(1) / N_[i].sum(1), [.025, .975]); hi = am & (S.z.to_numpy() >= 300); best = min(cf, key=lambda g: Er[g][am].mean())
    zo = s.z.to_numpy() / 1000; mo = np.stack([km.sample(x, Q) for x in M], 1); kk = np.isfinite(t).all(1); po = np.clip(mo + pred(zo, D.T, al, *best), 0, 1); o0, o1 = 100 * abs(mo - t)[kk].mean(), 100 * abs(po - t)[kk].mean(); g1, g2, g3 = ci[1] < 0, e2[hi].mean() <= e0[hi].mean(), o1 <= o0 + .1; ok = ok1 and g1 and g2 and g3; res.update(ok=bool(ok), best=list(best)); bi = lambda x, m: 100 * (x - T)[m].mean()  # noqa: E731
    o += [f"## 判定（目視のないアメダス {int(am.sum())} 地点×6か月。15 km以内の地点は使わない）", "", "選んだ設定（L km、k、標高の項）：" + "、".join(f"{k}の判定用 {v}" for k, v in ch.items()) + f"、全体 {best}", "", "|地点|数|V1.7：誤差（ずれ）|直した後：誤差（ずれ）|", "|---|---:|---:|---:|", *(f"|{n}|{int(m.sum())}|{e0[m].mean():.2f}（{bi(M7, m):+.2f}）|{e2[m].mean():.2f}（{bi(new, m):+.2f}）|" for n, m in (("アメダス全体", am), ("標高300 m未満", am & ~hi), ("標高300 m以上", hi), ("標高500 m以上", am & (S.z.to_numpy() >= 500))) if m.any()), f"|目視の地点|{int(kk.sum())}|{o0:.2f}（{100 * (mo - t)[kk].mean():+.2f}）|{o1:.2f}（{100 * (po - t)[kk].mean():+.2f}）|", "", f"アメダス全体の差：{d.mean():+.2f}（{ci[0]:+.2f}〜{ci[1]:+.2f}）", "", "月ごとのV1.7のずれ（標高300 m以上のアメダス）：" + "、".join(f"{m}月 {v:+.1f}" for m, v in zip(range(5, 11), 100 * (M7 - T)[hi].mean(0))), "直した後：" + "、".join(f"{m}月 {v:+.1f}" for m, v in zip(range(5, 11), 100 * (new - T)[hi].mean(0))), "", f"条件：(1) {'満たす' if g1 else '満たさない'}　(2) {'満たす' if g2 else '満たさない'}　(3) {'満たす' if g3 else '満たさない'}", "", f"→ **{'採用' if ok else '採用しない'}**"]
    Path("res").mkdir(exist_ok=True); json.dump(res, open("res/verdict_e3.json", "w")); Path("res/README_e3.md").write_text("\n".join(o) + "\n"); print("\n".join(o))



def e3map(new, out):
    """Apply E3 to the maps: six months, their mean, and the same May-October shift for 09:00 and 15:00."""
    import rasterio as rio, rasterio.shutil, kyushu_month as km, kyushu_budget as kb, slope_japan as sj  # noqa: F401
    from scipy.ndimage import map_coordinates as mc
    J = json.load(open(glob.glob("e3/**/verdict_e3.json", recursive=True)[0])); assert J["ok"]; L, k, el = J["best"]; S, F, hz, P, M7, HM, M, zz, q = inputs(); s, a = kb.stations(); s = s[s.ky].reset_index(drop=True); t = a[a.h.isin([9, 15])].pivot_table(index="STATION", columns="m", values="mean").reindex(s.STATION)[list(range(5, 11))].to_numpy(); Q = s[["lat", "lon"]].to_numpy(); D = km.km(P, Q); near = D.argmin(1); co = np.flatnonzero((D.min(1) <= 5) & (abs(S.z.to_numpy() - s.z.to_numpy()[near]) <= 100) & np.isfinite(t[near]).all(1)); n6 = np.tile(np.arange(6), len(co)); X = np.column_stack([np.eye(6)[n6], t[near[co]].ravel(), HM[co].ravel(), np.repeat(hz[co], 6)]); c = np.linalg.lstsq(X, F[co].ravel(), rcond=None)[0]; T = (F - c[:6] - c[7] * HM - c[8] * hz[:, None]) / c[6]; R = T - M7; z = S.z.to_numpy() / 1000; b = np.linalg.lstsq(np.column_stack([np.ones(len(z)), z]), R, rcond=None)[0][1] if el else np.zeros(6)
    la, lo = np.arange(34.6, 29.39, -.02), np.arange(128.4, 132.81, .02); N = np.stack(np.meshgrid(la, lo, indexing="ij"), -1).reshape(-1, 2); w = np.exp(-km.km(N, P) ** 2 / 2 / L ** 2); C = ((w @ (R - z[:, None] * b)) / (w.sum(1)[:, None] + k)).reshape(len(la), len(lo), 6); lat = sj.N - (np.arange(sj.NR) + .5) * sj.D; lon = sj.W + (np.arange(sj.NC) + .5) * sj.D; i0, i1 = np.searchsorted(-lat, [-34.31, -29.69]); j0, j1 = np.searchsorted(lon, [128.69, 132.51]); wn = np.s_[i0:i1, j0:j1]; LA, LO = np.meshgrid(lat[i0:i1], lon[j0:j1], indexing="ij"); tp = lambda x, u, v: np.clip((x - u + .3) / .3, 0, 1) * np.clip((v + .3 - x) / .3, 0, 1); W = tp(LA, 30, 34) * tp(LO, 129, 132.2); ij = [(34.6 - LA) / .02, (LO - 128.4) / .02]; zg = np.clip(np.nan_to_num(zz[wn]) / 1000, 0, z.max())  # noqa: E731
    G = [((mc(C[..., m].astype(np.float32), ij, order=1) + zg * b[m]) * W).astype(np.float32) for m in range(6)]; o = Path(out); o.mkdir(exist_ok=True); print("OUT stations", len(S), "highest %.0f m" % (1000 * z.max()), "elevation term by month (points per km)", (100 * b).round(1).tolist())
    def put(name, bands, desc, meta):
        with rio.open("t.tif", "w", driver="GTiff", width=sj.NC, height=sj.NR, count=len(bands), dtype="uint16", crs="EPSG:4326", transform=rio.transform.from_origin(sj.W, sj.N, sj.D, sj.D), nodata=65535, compress="deflate") as x:
            for i, (v, d) in enumerate(zip(bands, desc), 1): x.write(np.where(np.isfinite(v), np.round(np.clip(np.nan_to_num(v), 0, 1) * 1e4), 65535).astype(np.uint16), i); x.set_band_description(i, d)
            x.scales = [1e-4] * len(bands)
        rio.shutil.copy("t.tif", o / name, driver="COG", compress="DEFLATE", predictor="YES", overview_resampling="average")
    def rd(f):
        with rio.open(f) as r: return [np.where((x := r.read(i)) == 65535, np.nan, x * 1e-4).astype(np.float32) for i in range(1, r.count + 1)], r.descriptions
    X6, d6 = rd("z17/kiri_slope_cloud_500m_total_by_month.tif"); (tot, part), dt = rd("z17/kiri_slope_cloud_500m_total_estimate.tif"); (am, pm_), dh = rd(glob.glob("mp/**/kiri_slope_cloud_500m_total_morning_afternoon.tif", recursive=True)[0]); warm = tot - part; old = tot.copy()
    for m in range(6): X6[m][wn] += G[m]
    g = np.mean(G, 0); [x[wn].__iadd__(g) for x in (tot, am, pm_)]; part = np.maximum(tot - warm, 0); put("kiri_slope_cloud_500m_total_by_month.tif", X6, d6, None); put("kiri_slope_cloud_500m_total_estimate.tif", [tot, part], dt, None); put("kiri_slope_cloud_500m_total_morning_afternoon.tif", [am, pm_], dh, None); K = np.isfinite(tot[wn]) & (W == 1)
    for a_, b_ in ((0, 200), (200, 600), (600, 1000), (1000, 2000)): m = K & (zz[wn] >= a_) & (zz[wn] < b_); print("OUT Kyushu", f"{a_}-{b_} m", int(m.sum()), "total %.1f%% (V1.7 %.1f%%), months" % (100 * tot[wn][m].mean(), 100 * old[wn][m].mean()), [round(float(100 * x[wn][m].mean()), 1) for x in X6], "change by month", [round(float(100 * x[m].mean()), 1) for x in G])


if __name__ == "__main__": e3map(None, sys.argv[2]) if sys.argv[1] == "e3map" else dict(fetch=fetch, score=score, e3=e3)[sys.argv[1]]()
