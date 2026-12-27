"""Daily VIIRS true colour from NASA GIBS as an independent early-afternoon check (docs/AFTERNOON_PLAN.md). fetch SAT YEAR | score"""
import sys, glob, io, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, slope_v1 as sv, slope_v12_full as v12, hima500 as hm
U = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"; NM = {"j01": "20", "j02": "21"}; MAXD = 414.; OUTV, INV = [0, 110, 160, 210, 240, 255], [0, 30, 60, 120, 190, 255]


def shape(la):
    """Longitude of the ascending ground track relative to its longitude at 35 N (inclination 98.7 deg, period 101.44 min)."""
    i = np.radians(98.7)
    def f(a): u = np.arcsin(np.clip(np.sin(np.radians(a)) / np.sin(i), -1, 1)); return np.degrees(np.arctan2(np.cos(i) * np.sin(u), np.cos(u))) - u / (2 * np.pi) * 101.44 / 1436.07 * 360
    return f(np.asarray(la, float)) - f(35.)


def get(S, layer, d, box, w, h, fmt):
    err = None
    for k in range(4):
        try:
            r = S.get(U, params=dict(SERVICE="WMS", REQUEST="GetMap", VERSION="1.1.1", LAYERS=layer, STYLES="", SRS="EPSG:4326", BBOX=",".join(f"{x:.4f}" for x in box), WIDTH=w, HEIGHT=h, FORMAT=fmt, TIME=f"{d:%Y-%m-%d}", TRANSPARENT="TRUE" if "png" in fmt else "FALSE"), timeout=180)
            if r.status_code == 200 and r.headers.get("Content-Type", "").startswith("image"): return r.content
            err = f"{r.status_code} {r.text[:60]}"
        except Exception as e: err = type(e).__name__  # noqa: BLE001
        time.sleep(5 * (k + 1))
    print("OUT FAIL", layer[-30:], f"{d:%Y-%m-%d}", err, flush=True); return None


def track(png):
    """Longitudes of the ground tracks at 35 N from a 110-160 E strip, 34.5-35.5 N."""
    from PIL import Image
    x = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))[..., 3] > 128; o = []
    for r in range(0, x.shape[0], 5): c = np.flatnonzero(x[r]); o += [110 + float(v.mean()) / 100 - float(shape(35.5 - (r + .5) / 100)) for v in np.split(c, np.flatnonzero(np.diff(c) > 30) + 1) if 0 < len(v) < 60] if len(c) else []
    if not o: return []
    o = np.sort(o); return [float(np.median(v)) for v in np.split(o, np.flatnonzero(np.diff(o) > 5) + 1) if len(v) >= 5]


def fetch(sat, year):
    import requests
    from PIL import Image
    y = int(year); S = requests.Session(); S.headers["User-Agent"] = "kiri research (github.com/zuizui0223/kiri)"; q = np.load("p/px.npz"); la, lo = sj.latc(q["i"]), sj.lonc(q["j"]); sh = shape(la); D = pd.date_range(f"{y}-{'08' if y in (2020, 2023) else '05'}-01", f"{y}-10-31"); O, K, T = [], [], []
    for d in D:
        t = get(S, f"OrbitTracks_NOAA-{NM[sat]}_Ascending", d, (110, 34.5, 160, 35.5), 5000, 100, "image/png"); L = track(t) if t else []
        if not L: continue
        # cross-track distance: the track leans, so the east-west gap is shortened by the cosine of the lean
        lean = np.gradient(shape(np.array([34.9, 35.1])), .2)[0] * np.cos(np.radians(35)); near = np.min([abs(lo - (l + sh)) for l in L], 0) * 111.2 * np.cos(np.radians(la)) / np.sqrt(1 + lean ** 2); m = near <= MAXD
        if m.sum() < 1000: continue
        j0, j1 = int(q["j"][m].min()), int(q["j"][m].max()) + 1; i0, i1 = int(q["i"][m].min()), int(q["i"][m].max()) + 1; b = get(S, f"VIIRS_NOAA{NM[sat]}_CorrectedReflectance_TrueColor", d, (sj.W + j0 * sj.D, sj.N - i1 * sj.D, sj.W + j1 * sj.D, sj.N - i0 * sj.D), j1 - j0, i1 - i0, "image/jpeg")
        if b is None: continue
        x = np.asarray(Image.open(io.BytesIO(b)).convert("RGB")); v = np.full(len(la), 255, np.uint8); p = x[q["i"][m] - i0, q["j"][m] - j0]; r = np.interp(p[:, 0].astype(float), OUTV, INV) / 255 * 1.11 - .01; v[m] = np.where(p.max(1) <= 2, 255, np.clip(np.round(r * 200), 0, 250)); O.append(v); K.append(f"{d:%Y%m%d}"); T.append(L)
        if len(K) % 20 == 1: print("OUT", sat, K[-1], "tracks", np.round(L, 1).tolist(), "share %.2f" % m.mean(), "median code", int(np.median(v[v < 255])) if (v < 255).any() else None, flush=True)
    Path("a").mkdir(exist_ok=True); O = np.array(O)
    for c, k in enumerate(np.array_split(np.arange(len(la)), sv.NCH)): np.savez_compressed(f"a/a{c}_{sat}_{y}.npz", a=O[:, k])
    np.savez_compressed(f"a/d_{sat}_{y}.npz", d=np.array(K)); print("OUT done", sat, y, "days", len(K), "of", len(D), "looks per pixel %.0f" % (O < 255).sum(0).mean())


def score():
    import two_sat as ts, composite as co
    from scipy.ndimage import uniform_filter
    rng = np.random.default_rng(0); bt = ts.boot(rng); q = np.load("p/px.npz"); P = len(q["z"]); z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; hill = z >= 200; F = sorted(glob.glob("a/**/d_*.npz", recursive=True)); nm = [Path(f).stem[2:] for f in F]; days = np.concatenate([np.load(f)["d"] for f in F]).astype(str); sat = np.concatenate([np.full(len(np.load(f)["d"]), int(n[2])) for f, n in zip(F, nm)]); mon = np.array([int(d[4:6]) for d in days]); hid = {}
    for m in sorted({d[:6] for d in days}):
        ym = f"{m[:4]}-{m[4:]}"; g = glob.glob(f"y/**/m_{ym}.npz", recursive=True)
        if not g: print("OUT no Himawari classes for", ym); continue
        t = pd.to_datetime(np.load(g[0])["t"], format="ISO8601"); hid.update({(f"{x + pd.Timedelta(hours=9):%Y%m%d}", x.hour): (ym, i) for i, x in enumerate(t) if x.hour in (3, 6)})
    a, b = np.zeros((2, P), np.float32), np.zeros((2, P), np.float32); par = np.array([pd.Timestamp(str(d)).dayofyear % 2 for d in days]); ok = np.array([(d, 3) in hid and (d, 6) in hid for d in days]); print("OUT scenes", len(days), "with Himawari classes", int(ok.sum()))
    for c, k in enumerate(np.array_split(np.arange(P), sv.NCH)):
        A = np.concatenate([np.load(str(Path(f).parent / f"a{c}_{n}.npz"))["a"] for f, n in zip(F, nm)]); y = sj.classify(A, np.zeros(A.shape, bool), sat, mon, np.ones(len(days), bool)); cache = {}
        for n in np.flatnonzero(ok):
            v = []
            for h in (3, 6):
                ym, i = hid[(days[n], h)]
                if ym not in cache: cache.clear(); cache[ym] = np.load(glob.glob(f"y/**/c{c}_{ym}.npz", recursive=True)[0])["y"]
                v.append(cache[ym][i] <= 1)
            w = v[0] & v[1] & (y[n] <= 1); b[par[n], k] += w; a[par[n], k] += w & (y[n] == 1)
        print("OUT chunk", c, A.shape, "cloud %.3f" % (y[y < 255] == 1).mean(), flush=True)
    full = lambda x: (lambda o: (o.__setitem__((q["i"], q["j"]), x), o)[1])(np.full((sj.NR, sj.NC), np.nan, np.float32)); n = b.sum(0); V = full(np.where(n >= 40, a.sum(0) / np.maximum(n, 1), np.nan)); H = [full(np.where((n >= 40) & (b[s] >= 15), a[s] / np.maximum(b[s], 1), np.nan)) for s in (0, 1)]; hl = q["z"] >= 200; print("OUT looks used, median", np.median(n[hl]), "quartiles", np.quantile(n[hl], [.25, .75]), "coverage %.3f" % (n[hl] >= 40).mean(), "low share %.3f" % np.nanmean(V[hill]))  # noqa: E731
    keys = ("warm_0800", "warm_1030", "warm_1200", "warm_1500"); L = v12.layers("st0", q, keys); GK = {h: x for h, x in co.gk(q).items() if h[0] in "01"}; C = {k: L[k] + co.W * co.hp(GK[k[5:]] - L[k]) for k in keys}; mk = lambda M: (M["warm_1200"] + M["warm_1500"]) / 2; X = {"V1.3.1": mk(L), "合成": mk(C), "GK2A": (GK["1200"] + GK["1500"]) / 2, "V1.3.1の10:30": L["warm_1030"], "V1.3.1の8:00": L["warm_0800"], "ref": H[1]}; R = []  # noqa: E731
    for i in range(0, sj.NR, 200):
        for o in range(0, sj.NC, 200):
            s = np.s_[i:i + 200, o:o + 200]; m = hill[s] & np.isfinite(V[s]) & np.isfinite(H[0][s]) & np.logical_and.reduce([np.isfinite(x[s]) for x in X.values()])
            if m.sum() < 400: continue
            r = {k: hm.resid(x[s], z[s], m)[0] for k, x in {**X, "v": V, "h0": H[0]}.items()}; g = np.logical_and.reduce([np.isfinite(x) for x in r.values()]); d = dict(lat=int(sj.N - 1 - i / 200), lon=int(sj.W + o / 200), n=int(g.sum()))
            for me, w in (("d", 0), ("5", 10), ("2", 5)):
                f = uniform_filter(g.astype(float), w) if w else None; p = {k: (x - uniform_filter(np.where(g, np.nan_to_num(x), 0), w) / np.maximum(f, 1e-6)) if w else x for k, x in r.items()}; e = g & (f > .5) if w else g
                for k in X: d[f"{k}_{me}"] = ts.cc(p[k][e], p["h0"][e]) if k == "ref" else ts.cc(p[k][e], p["v"][e])
            R.append(d)
    D = pd.DataFrame(R); gr = (D.lat // 2 * 1000 + D.lon // 2).to_numpy(); fm = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）、{x[3]}/{x[4]}"; ME = {"d": "同じ標高での差", "5": "約5 kmより細かい部分", "2": "約2.5 kmより細かい部分"}; dd = {me: bt((D[f"合成_{me}"] - D[f"V1.3.1_{me}"]).to_numpy(), gr) for me in ME}; ok = all(dd[me][0] > 0 and dd[me][1] >= -.005 for me in ("d", "2")); rel = {me: (lambda r: 2 * r / (1 + r))(D[f"ref_{me}"].mean()) for me in ME}; vv = bt(D["V1.3.1_d"].to_numpy(), gr)  # noqa: E731
    md = ["# 昼すぎの大きな独立データ（VIIRS、13:30ごろ、2020〜2026年の5〜10月）", "", "手順：docs/AFTERNOON_PLAN.md", "", f"場面 {len(days)}、1画素で使えた観測（山地の中央値）{np.median(n[hl]):.0f}回（四分位 {np.quantile(n[hl], .25):.0f}〜{np.quantile(n[hl], .75):.0f}）、1°区画 {len(D)}", "", "## 12:00と15:00の平均の地図との相関（区画の平均）", "", "|細かさ|V1.3.1|2機合成|GK2Aだけ|合成−V1.3.1（95%区間）、上の区画|VIIRSの信頼性|", "|---|---:|---:|---:|---|---:|"] + [f"|{ME[me]}|{D[f'V1.3.1_{me}'].mean():.3f}|{D[f'合成_{me}'].mean():.3f}|{D[f'GK2A_{me}'].mean():.3f}|{fm(dd[me])}|{rel[me]:.2f}|" for me in ME] + ["", f"公開中のV1.3.1の12:00・15:00（同じ標高での差）：{fm(vv)}で正", f"参考：V1.3.1の8:00の地図とは {D['V1.3.1の8:00_d'].mean():.3f}、10:30の地図とは {D['V1.3.1の10:30_d'].mean():.3f}", "", "## 判定", "", f"→ **{'合成版を全部の時刻で採用する' if ok else '合成は10:30の層と100 m版に限る。ほかはV1.3.1のまま'}**"]
    Path("res").mkdir(exist_ok=True); D.round(4).to_csv("res/cells.csv", index=False); json.dump(dict(all_hours=bool(ok)), open("res/verdict.json", "w")); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md)); Path("lay").mkdir(exist_ok=True); np.savez_compressed("lay/viirs1330.npz", a=a.astype(np.uint16), b=b.astype(np.uint16))


if __name__ == "__main__": fetch(*sys.argv[2:4]) if sys.argv[1] == "fetch" else score()
