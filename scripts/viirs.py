"""VIIRS cloud mask over Japan in the early afternoon, against kiri at 12:00 and 15:00 (docs/SLOPE_VIIRS_PLAN.md). fetch SAT PART | score"""
import sys, glob, re, io, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, slope_v1 as sv, hima500 as hm
B = {"npp": "noaa-nesdis-snpp-pds", "j01": "noaa-nesdis-n20-pds", "j02": "noaa-nesdis-n21-pds"}
DAYS = pd.date_range("2026-09-25", "2026-11-30"); NP = 4


def ls(b, p):
    import requests
    o, tok = [], None
    while True:
        r = requests.get(f"https://{b}.s3.amazonaws.com/", params={"list-type": 2, "prefix": p, **({"continuation-token": tok} if tok else {})}, timeout=60).text; o += re.findall(r"<Key>([^<]+)</Key>", r); tok = (re.findall(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", r) or [None])[0]
        if not tok: return o


def fetch(sat, part):
    import requests, h5py, fsspec
    from scipy.spatial import cKDTree
    q = np.load("p/px.npz"); la, lo = sj.latc(q["i"]), sj.lonc(q["j"]); xyz = lambda a, o: np.stack([np.cos(np.radians(a)) * np.cos(np.radians(o)), np.cos(np.radians(a)) * np.sin(np.radians(o)), np.sin(np.radians(a))], -1); X = xyz(la, lo).astype(np.float32); b = B[sat]; O, D = [], []  # noqa: E731
    def corners(k):
        try:
            with fsspec.filesystem("http", block_size=2 ** 16, skip_instance_cache=True).open(f"https://{b}.s3.amazonaws.com/{k}") as fh, h5py.File(fh) as f: v = {c: [float(np.ravel(f.attrs[f"geospatial_{s}_scanline_{e}_fov_{c}"])[0]) for s in ("first", "last") for e in ("first", "last")] for c in ("lat", "lon")}
            return k, min(v["lat"]) < 46.5 and max(v["lat"]) > 28 and min(v["lon"]) < 150 and max(v["lon"]) > 125 and max(v["lon"]) - min(v["lon"]) < 180
        except Exception as e: print("OUT head", k[-60:], type(e).__name__, flush=True); return k, False  # noqa: BLE001
    for day in np.array_split(DAYS, NP)[part]:
        K = [k for k in ls(b, f"VIIRS-JRR-CloudMask/{day:%Y/%m/%d}/") if re.search(r"_s\d{8}0[345]", k.replace(f"{day:%Y%m%d}", "00000000"))]
        with ThreadPoolExecutor(12) as ex: K = [k for k, ok in ex.map(corners, K) if ok]
        o = np.full(len(la), 255, np.uint8)
        for k in K:
            try:
                r = requests.get(f"https://{b}.s3.amazonaws.com/{k}", timeout=180); r.raise_for_status()
                with h5py.File(io.BytesIO(r.content)) as f: A, L, M = f["Latitude"][:], f["Longitude"][:], f["CloudMask"][:]
            except Exception as e: print("OUT FAIL", k[-60:], type(e).__name__, flush=True); continue  # noqa: BLE001
            Y = xyz(A, L); nad = Y[:, 1599:1601].mean(1); nad /= np.linalg.norm(nad, axis=1, keepdims=True); g = np.arccos(np.clip((Y * nad[:, None]).sum(-1), -1, 1)); vz = np.degrees(np.arctan2(np.sin(g), np.cos(g) - 6371 / 7205)); ok = (vz < 30) & (M >= 0) & (M <= 3) & (A > 27) & (A < 47.5) & (L > 125) & (L < 149)
            if ok.sum() < 1000: continue
            d, i = cKDTree(Y[ok]).query(X, distance_upper_bound=1 / 6371, workers=-1); h = np.isfinite(d); o[h] = (M[ok][i[h]] >= 2).astype(np.uint8)
        O.append(o); D.append(f"{day:%Y%m%d}"); print("OUT", sat, f"{day:%Y-%m-%d}", "granules", len(K), "covered %.2f" % (o < 255).mean(), "cloud %.2f" % (o[o < 255].mean() if (o < 255).any() else np.nan), flush=True)
    Path("vi").mkdir(exist_ok=True); np.savez_compressed(f"vi/vi_{sat}_{part}.npz", o=np.array(O), d=np.array(D))


def score():
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); P = len(q["z"]); HO = [23, 1, 3, 6]; z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]
    M = {m: np.load(glob.glob(f"hh/**/hh_{m}.npz", recursive=True)[0])["t"] for m in ("2026-09", "2026-10", "2026-11")}; vers = {"P0": "cl/**/p0_", "V1.2": "cl/**/p2_"}
    if glob.glob("y/**/c0_2026-10.npz", recursive=True): vers["V1.3"] = None
    def cube(v, m):
        if v == "V1.3": F = [glob.glob(f"y/**/c{k}_{m}.npz", recursive=True)[0] for k in range(sv.NCH)]
        else: F = [glob.glob(f"{vers[v]}{m}_{k}.npz", recursive=True)[0] for k in range(sv.NCH)]
        return np.concatenate([np.load(f)["y"] for f in F], 1)
    VI = {}
    for f in glob.glob("vi/**/vi_*.npz", recursive=True):
        g = np.load(f)
        for d, o in zip(g["d"], g["o"]): VI.setdefault(str(d), []).append(o)
    n = np.zeros((4, P), np.float32); kv = np.zeros((4, P), np.float32); kk = {v: np.zeros((4, P), np.float32) for v in vers}; nn, vv = np.zeros(P, np.float32), np.zeros(P, np.float32); kc = {v: np.zeros(P, np.float32) for v in vers}
    for m, ts in M.items():
        T = pd.to_datetime(ts, format="ISO8601"); jst = T + pd.Timedelta(hours=9); C = {v: cube(v, m) for v in vers}; ix = {(f"{j:%Y%m%d}", t.hour): i for i, (t, j) in enumerate(zip(T, jst))}
        for d in sorted({k[0] for k in ix}):
            for o in VI.get(d, []):
                for h, hh in enumerate(HO):
                    i = ix.get((d, hh))
                    if i is None: continue
                    w = (o < 255) & (C["V1.2"][i] <= 1) & (C["P0"][i] <= 1); w = w & (C["V1.3"][i] <= 1) if "V1.3" in vers else w; n[h] += w; kv[h] += w & (o == 1); [np.add(kk[v][h], w & (C[v][i] == 1), out=kk[v][h]) for v in vers]
                a, b = ix.get((d, 3)), ix.get((d, 6))
                if a is not None and b is not None:
                    w = (o < 255) & np.logical_and.reduce([(C[v][i] <= 1) for v in vers for i in (a, b)]); nn += w; vv += w & (o == 1); [np.add(kc[v], w * ((C[v][a] == 1) + (C[v][b] == 1).astype(np.float32)) / 2, out=kc[v]) for v in vers]
    full = lambda x: (lambda o: (o.__setitem__((q["i"], q["j"]), x), o)[1])(np.full((sj.NR, sj.NC), np.nan, np.float32)); rt = lambda a, b: np.where(b >= 15, a / np.maximum(b, 1), np.nan)  # noqa: E731
    F = {"v": full(rt(vv, nn)), **{v: full(rt(kc[v], nn)) for v in vers}}; H = {(v, h): (full(rt(kv[h], n[h])), full(rt(kk[v][h], n[h]))) for v in vers for h in range(4)}; R = []; cc = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if len(a) > 300 and a.std() > 0 and b.std() > 0 else np.nan  # noqa: E731
    for a in range(0, sj.NR, 200):
        for o in range(0, sj.NC, 200):
            s = np.s_[a:a + 200, o:o + 200]; m = (z[s] >= 200) & np.isfinite(F["v"][s])
            if m.sum() < 400: continue
            r = {k: hm.resid(x[s], z[s], m)[0] for k, x in F.items()}; k = np.logical_and.reduce([np.isfinite(x) for x in r.values()]); d = dict(lat=int(sj.N - 1 - a / 200), lon=int(sj.W + o / 200), n=int(k.sum()), **{v: cc(r[v][k], r["v"][k]) for v in vers})
            for (v, h), (x, y) in H.items():
                mm = (z[s] >= 200) & np.isfinite(x[s]) & np.isfinite(y[s])
                if mm.sum() >= 400: e, g = hm.resid(x[s], z[s], mm)[0], hm.resid(y[s], z[s], mm)[0]; w = np.isfinite(e) & np.isfinite(g); d[f"{v}_{h}"] = cc(e[w], g[w])
            R.append(d)
    D = pd.DataFrame(R); g = (D.lat // 2 * 1000 + D.lon // 2).to_numpy()
    def bt(x): u = pd.DataFrame(dict(x=np.asarray(x, float), g=g)).dropna().groupby("g").x.agg(["sum", "count"]); ix = rng.integers(0, len(u), (10000, len(u))); b = u["sum"].to_numpy()[ix].sum(1) / u["count"].to_numpy()[ix].sum(1); return float(np.nanmean(x)), *map(float, np.quantile(b, [.025, .975])), int((np.asarray(x) > 0).sum()), int(np.isfinite(np.asarray(x, float)).sum())
    fm = lambda x: f"{x[0]:+.3f}（{x[1]:+.3f}〜{x[2]:+.3f}）、正 {x[3]}/{x[4]}"; V = list(vers); main = bt(D["V1.2"])  # noqa: E731
    md = ["# 昼すぎの地図の検証（VIIRS、2026年9月25日〜11月30日、13:30ごろ）", "", "手順：docs/SLOPE_VIIRS_PLAN.md", "", f"日数 {len(VI)}、画素あたりの共通の観測 中央値 {np.median(nn[nn > 0]):.0f}、1°区画 {len(D)}", "", "|版|VIIRSとの相関（12:00と15:00の平均、同じ標高での差）|", "|---|---|"] + [f"|{v}|{fm(bt(D[v]))}|" for v in V] + ["", "|差|平均（95%区間）|", "|---|---|"] + [f"|{b}−{a}|{fm(bt(D[b] - D[a]))}|" for a, b in zip(V, V[1:])] + ["", "|kiriの時刻|" + "|".join(V) + "|", "|---|" + "---:|" * len(V)] + [f"|{t}|" + "|".join(f"{D[f'{v}_{h}'].mean():.3f}" for v in V) + "|" for h, t in enumerate(("8:00", "10:30", "12:00", "15:00"))] + ["", f"→ **{'昼すぎの地図も、山の中の雲の場所を表している' if main[1] > 0 and main[3] >= .8 * main[4] else '確かめられない'}**（V1.2）"]
    Path("res").mkdir(exist_ok=True); D.round(4).to_csv("res/viirs_cells.csv", index=False); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md)); json.dump(dict(ok=bool(main[1] > 0)), open("res/viirs.json", "w"))


if __name__ == "__main__": fetch(sys.argv[2], int(sys.argv[3])) if sys.argv[1] == "fetch" else score()
