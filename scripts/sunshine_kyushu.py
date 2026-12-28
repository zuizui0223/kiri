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


if __name__ == "__main__": fetch() if sys.argv[1] == "fetch" else score()
