"""V1.3.1: smooth edge of the high-cloud flag (docs/STRIPE_PLAN.md). hid YEAR | classify K | full MONTH | compare"""
import sys, glob, re, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, slope_v1 as sv, slope_v12_full as v12, slope_v13 as v13


LEV = np.arange(4000, 6501, 500)


def flag(h8, R, C, lim):
    """Cloud top above the limit: the 2-km flags are blurred (0.7 cell) and read between the cells, at least one half counts as hidden."""
    from scipy.ndimage import gaussian_filter as gf, map_coordinates as mc
    h = h8.astype(np.float32) * 50; k = np.clip((lim - LEV[0]) / 500, 0, len(LEV) - 1.001); i = k.astype(int); w = (k - i).astype(np.float32); s = np.zeros(len(lim), np.float32); B = {}
    for n in np.unique(np.r_[i, i[w > 0] + 1]): B[n] = gf((h > LEV[n]).astype(np.float32), .7)
    for n in np.unique(i): u = i == n; a = mc(B[n], [R[u], C[u]], order=1, mode="nearest"); s[u] = a * (1 - w[u]) + (mc(B[n + 1], [R[u], C[u]], order=1, mode="nearest") * w[u] if n + 1 in B else 0)
    return s >= .5


def hid(year):
    q = np.load("p/px.npz"); G = v12.geo(); r0, _, c0, _ = v13.window(G); O = v12.offsets(); lim = np.maximum(4000, G["z"] + 2000); Path("hs").mkdir(exist_ok=True); ix = np.array_split(np.arange(len(q["z"])), sj.NCH)
    for f in sorted(glob.glob(f"hh/**/hh_{year}-*.npz", recursive=True)):
        m = Path(f).stem[3:]; h = np.load(f); T = pd.to_datetime(h["t"], format="ISO8601"); H, S = h["h"], h["s"]; o = np.zeros((len(T), len(q["z"])), bool)
        for i, t in enumerate(T):
            if h["ok"][i]: a, b = O[(f"{t:%Y-%m}", int(S[i]), t.hour)]; o[i] = flag(H[i], G["R"] + a - r0, G["C"] + b - c0, lim)
        [np.savez_compressed(f"hs/h{k}_{m}.npz", h=np.packbits(o[:, x], axis=1)) for k, x in enumerate(ix)]; np.savez_compressed(f"hs/ok_{m}.npz", ok=h["ok"], t=h["t"]); print("OUT", m, len(T), "hidden %.3f" % o[h["ok"]].mean(), flush=True)


def classify(k):
    q = np.load("p/px.npz"); P = len(np.array_split(np.arange(len(q["z"])), sv.NCH)[k]); F = sorted(glob.glob(f"o/**/c{k}_*.npz", recursive=True)); mo = [re.search(r"(\d{4}-\d\d)\.npz", f)[1] for f in F]; assert len(F) == 68, len(F); M = [np.load(re.sub(r"c\d+_", "m_", f)) for f in F]; a, hi, dif = [], [], []
    for f, m, w in zip(F, mo, M):
        g = np.load(f); old = np.unpackbits(g["h"], axis=1)[:, :P].astype(bool); s = np.load(glob.glob(f"hs/**/ok_{m}.npz", recursive=True)[0]); assert (s["t"] == w["t"]).all(), m; new = np.unpackbits(np.load(glob.glob(f"hs/**/h{k}_{m}.npz", recursive=True)[0])["h"], axis=1)[:, :P].astype(bool); a.append(g["a"]); hi.append(np.where(s["ok"][:, None], new, old)); dif.append((hi[-1] != old).mean())
    a, hi = np.concatenate(a), np.concatenate(hi); t = pd.to_datetime(np.concatenate([m["t"] for m in M]), format="ISO8601"); sat = np.concatenate([m["s"] for m in M]); hod = np.asarray(t.hour); j = t + pd.Timedelta(hours=9); mon = np.asarray(j.month); half = np.asarray((j.tz_convert(None) - pd.Timestamp("2020-08-01")).days // 10 % 2).astype(bool); e = np.cumsum([0] + [len(m["t"]) for m in M])
    def cls(sel): y = np.full(a.shape, 255, np.uint8); [np.copyto(y, sj.classify(a, hi, hod, mon, sel & (sat == s)), where=(sel & (sat == s))[:, None]) for s in (8, 9)]; return y
    def sav(n, y): [(Path(f"cn/{m[:4]}").mkdir(parents=True, exist_ok=True), np.savez_compressed(f"cn/{m[:4]}/{n}_{m}_{k}.npz", y=y[e[i]:e[i + 1]])) for i, m in enumerate(mo)]
    y = cls(np.ones(len(t), bool)); sav("p0", y); print("OUT chunk", k, a.shape, "low %.4f, flag changed %.4f" % ((y[y < 255] == 1).mean(), np.mean(dif)), flush=True); del y; y = cls(half); w = cls(~half); np.copyto(y, w, where=(~half)[:, None]); sav("ph", y)


def full(month):
    M, h, T, off = v13.setup(month); cub = lambda d, v: np.concatenate([np.load(glob.glob(f"{d}/**/{v}_{month}_{k}.npz", recursive=True)[0])["y"] for k in range(sv.NCH)], 1); y0, yh, y2 = cub("cn", "p0"), cub("cn", "ph"), cub("cl", "p2"); o, oh = np.empty_like(y0), np.empty_like(y0); HH = h["h"]  # noqa: E731
    for i in range(len(T)):
        if not h["ok"][i]: o[i] = oh[i] = y2[i]; continue
        ix, _ = M.index(M.field(HH[i]), off[i], 0); f = lambda y: M.apply(y, np.where(y2[i] >= 2, y, y2[i]), ix); o[i], oh[i] = f(y0[i]), f(yh[i])  # noqa: E731, B023
    Path("y").mkdir(exist_ok=True); m = np.load(glob.glob(f"o/**/m_{month}.npz", recursive=True)[0]); np.savez_compressed(f"y/m_{month}.npz", **{k: m[k] for k in m.files})
    for c, k in enumerate(np.array_split(np.arange(o.shape[1]), sv.NCH)): np.savez_compressed(f"y/c{c}_{month}.npz", y=o[:, k], yh=oh[:, k])
    print("OUT", month, len(T), "low %.4f hidden %.4f" % ((o[o < 255] == 1).mean(), (o[o < 255] == 2).mean()), flush=True)


def compare():
    import two_sat as ts, hima500 as hm
    rng = np.random.default_rng(0); bt = ts.boot(rng); q = np.load("p/px.npz"); G = v12.geo(); z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; hill = z >= 200; HH = ("0800", "1030", "1200", "1500"); keys = ("t1030_son", "halfA", "halfB", "warm", "warm_high", "warm_corrected", "annual", *("warm_" + h for h in HH)); V = ("V1.3", "V1.3.1"); L = {v: v12.layers(d, q, keys) for v, d in zip(V, ("st3", "st4"))}; S, N = np.zeros_like(z), np.zeros_like(z)
    for f in glob.glob("s2o/**/s2_*.npz", recursive=True): g = np.load(f); S += g["s"]; N += g["c"]
    S = np.where((N > 0) & (z > 0), S / np.maximum(N, 1), np.nan); rows = []
    for a in range(0, sj.NR, 200):
        for o in range(0, sj.NC, 200):
            s = np.s_[a:a + 200, o:o + 200]; m = hill[s] & np.isfinite(S[s]) & np.logical_and.reduce([np.isfinite(L[v][k][s]) for v in V for k in keys])
            if m.sum() < 400: continue
            r = lambda x: hm.resid(x[s], z[s], m)[0]; rs = r(S); k0 = np.isfinite(rs); d = dict(lat=int(sj.N - 1 - a / 200), lon=int(sj.W + o / 200), n=int(m.sum()))  # noqa: E731, B023
            for v in V: x, u, w = (r(L[v][k])[k0] for k in ("t1030_son", "halfA", "halfB")); d[f"s2_{v}"], d[f"t1_{v}"] = ts.cc(x, rs[k0]), ts.cc(u, w)
            for k in ("warm", *("warm_" + h for h in HH)): d["r_" + k] = ts.cc(r(L["V1.3.1"][k])[k0], r(L["V1.3"][k])[k0]); d.update({f"m_{k}_{v}": float(L[v][k][s][m].mean()) for v in V})
            rows.append(d)
    D = pd.DataFrame(rows); gr = (D.lat // 2 * 1000 + D.lon // 2).to_numpy(); F = lambda x: f"{x[0]:+.4f}（{x[1]:+.4f}〜{x[2]:+.4f}）、{x[3]}/{x[4]}"; E = ts.landsat({v: L[v]["warm_1030"] for v in V}, z); res = {me: bt((g["V1.3.1"] - g["V1.3"]).to_numpy(), g.g) for me, g in E.groupby("metric", sort=False)}; t1, s2 = (bt((D[f"{k}_V1.3.1"] - D[f"{k}_V1.3"]).to_numpy(), gr) for k in ("t1", "s2"))  # noqa: E731
    gz = {(v, k): v13.grid_ratio(L[v][k][q["i"], q["j"]], G, q, q["z"] >= 200) for v in V for k in ("warm", "annual", "warm_high", "warm_corrected", *("warm_" + h for h in HH))}; off = lambda v, k: float(np.mean([abs(x - 1) for x in gz[(v, k)]])); cut = {h: 1 - off("V1.3.1", "warm_" + h) / off("V1.3", "warm_" + h) for h in HH}; a, b = res["約5 km"], res["約2.5 km"]  # noqa: E731
    J = {"縞：4つの時刻すべてで減る": all(v > 0 for v in cut.values()), "縞：8:00と15:00で3割以上減る": min(cut["0800"], cut["1500"]) >= .3, "Landsat 約5 kmを落とさない": a[0] >= -.002 and a[1] >= -.005, "Landsat 約2.5 kmを落とさない": b[0] >= -.002 and b[1] >= -.005, "再現性（低下0.02以内）": t1[0] >= -.02}; ok = all(J.values()); NM = {"warm": "5〜10月の平均", "annual": "年平均", "warm_high": "隠れた割合", "warm_corrected": "隠れた時刻を除いた頻度", **{"warm_" + h: f"{h[:2]}:{h[2:]}" for h in HH}}
    md = ["# V1.3.1：縞を直した版の結果（500 m）", "", "手順：docs/STRIPE_PLAN.md", "", "## 縞（2 km格子の境目の段差の比。南北、東西。1なら縞なし）", "", "|層|V1.3|V1.3.1|1からのずれの減り方|", "|---|---|---|---:|"] + [f"|{n}|{gz[('V1.3', k)][0]:.3f}、{gz[('V1.3', k)][1]:.3f}|{gz[('V1.3.1', k)][0]:.3f}、{gz[('V1.3.1', k)][1]:.3f}|{100 * (1 - off('V1.3.1', k) / off('V1.3', k)):.0f}%|" for k, n in NM.items()] + ["", "## Landsat（17山域、10:30）", "", "|指標|V1.3|V1.3.1|差（95%区間）、上の山域|", "|---|---:|---:|---|"] + [f"|{me}|{g['V1.3'].mean():.4f}|{g['V1.3.1'].mean():.4f}|{F(res[me])}|" for me, g in E.groupby("metric", sort=False)] + ["", f"## 再現性など（{len(D)}区画）", "", "||V1.3|V1.3.1|差|", "|---|---:|---:|---|"] + [f"|{n}|{D[k + '_V1.3'].mean():.4f}|{D[k + '_V1.3.1'].mean():.4f}|{F(x)}|" for n, k, x in (("日付を分けた相関", "t1", t1), ("Sentinel-2（開発用）", "s2", s2))]
    md += ["", "|層|平均 V1.3|平均 V1.3.1|同じ標高での差の相関|", "|---|---:|---:|---:|"] + [f"|{NM[k]}|{100 * D[f'm_{k}_V1.3'].mean():.2f}%|{100 * D[f'm_{k}_V1.3.1'].mean():.2f}%|{D['r_' + k].mean():.4f}|" for k in ("warm", *("warm_" + h for h in HH))] + ["", "## 判定", ""] + [f"- {k}：{'満たす' if v else '満たさない'}" for k, v in J.items()] + ["", f"→ **{'500 m版をV1.3.1の候補として採用。100 m版を作り直す' if ok else '不採用。V1.3を続ける'}**"]
    Path("res").mkdir(exist_ok=True); D.round(4).to_csv("res/cells.csv", index=False); E.round(4).to_csv("res/landsat.csv", index=False); json.dump(dict(adopt=bool(ok)), open("res/adopt.json", "w")); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; {"hid": lambda: hid(a[0]), "classify": lambda: classify(int(a[0])), "full": lambda: full(a[0]), "compare": compare}[c]()
