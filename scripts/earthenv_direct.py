"""EarthEnv (MODIS 1 km) against kiri V1.7 on cloud itself: pattern, amount, dryness (docs/EARTHENV_PLAN.md). crop MONTH | score. Aggregates only."""
import glob, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
BB = (122., 24., 147., 46.); MS = range(5, 11)


def crop(m):
    import requests, rasterio as rio
    fs = requests.get("https://api.figshare.com/v2/articles/1531955/files?page_size=100", timeout=60).json(); x = next(a for a in fs if a["name"] == f"MCD09_mean_{m:02d}.tif")
    for k in range(5):
        try:
            with requests.get(x["download_url"], stream=True, timeout=180) as r:
                r.raise_for_status()
                with open("ee.tif", "wb") as w: [w.write(b) for b in r.iter_content(1 << 20)]
            assert Path("ee.tif").stat().st_size == x["size"]; break
        except Exception as e: print("OUT", str(e)[:100]); time.sleep(10 * (k + 1))  # noqa: BLE001
    with rio.open("ee.tif") as s: w = rio.windows.from_bounds(*BB, s.transform).round_offsets().round_lengths(); a = s.read(1, window=w, masked=True).astype(np.float32).filled(np.nan) / 1e4; t = s.window_transform(w)
    Path("ee").mkdir(exist_ok=True); np.savez_compressed(f"ee/ee_{m:02d}.npz", a=a, t=np.array(t)[:6]); print("OUT", m, a.shape, "mean %.3f range %.3f-%.3f finite %.3f" % (np.nanmean(a), np.nanmin(a), np.nanmax(a), np.isfinite(a).mean()), t)


def ee():
    from affine import Affine
    X = {m: np.load(glob.glob(f"ee/**/ee_{m:02d}.npz", recursive=True)[0]) for m in MS}; return [X[m]["a"] for m in MS], Affine(*X[5]["t"])


def at(a, t, lon, lat):
    """Bilinear value at points, missing neighbours left out."""
    c, r = (np.asarray(lon) - t.c) / t.a - .5, (np.asarray(lat) - t.f) / t.e - .5; i, j = np.floor(r).astype(int), np.floor(c).astype(int); S = W = 0
    for di in (0, 1):
        for dj in (0, 1): w = (1 - abs(r - i - di)) * (1 - abs(c - j - dj)); v = a[np.clip(i + di, 0, a.shape[0] - 1), np.clip(j + dj, 0, a.shape[1] - 1)]; k = np.isfinite(v); S = S + np.where(k, w * np.nan_to_num(v), 0); W = W + w * k
    return np.where(W > .3, S / np.maximum(W, 1e-9), np.nan)


def pattern(o, res, rng):
    import fine100 as f, modis250 as md, modis250_pm as pm, openland as ol, holdout12 as h
    f.RG.update(md.AR); E, t = ee(); mean = np.nanmean(E, 0); R = []; T = [*md.A16, *md.H14]; B = (("10 km以内", lambda x, m: x - f.box(x, m, (101, 101))), ("500 m〜2.5 km", lambda x, m: f.box(x, m, (5, 5)) - f.box(x, m)), ("2.5〜10 km", lambda x, m: f.box(x, m) - f.box(x, m, (101, 101))))
    for key in T:
        if os.path.islink("m"): os.unlink("m")
        os.symlink("m2" if key in md.H14 else "m1", "m"); g = dict(np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0])); O = dict(np.load(glob.glob(f"l/**/l_{key}.npz", recursive=True)[0])); H, W, tr = f.grid(key); lo, la = np.meshgrid(tr.c + (np.arange(W) + .5) * tr.a, tr.f + (np.arange(H) + .5) * tr.e); x = at(mean, t, lo, la).astype(np.float32); V, _ = pm.viirs(key); wood = (g["tree"] >= .8) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & (g["t_z"] > 100); z = g["t_z"].astype(np.float32); q5 = lambda *b: np.mean([ol.get("z17/kiri_slope_cloud_500m.tif", c, key) for c in b], 0)  # noqa: E731
        for ref, (L, a, b), M in (("CFMask", (O["l8q"], O["l8q_a"], O["l8q_b"]), {"EarthEnv": x, "kiri 500 m": q5("warm_1030"), "kiri 細かい版": ol.get("z17/kiri_slope_cloud_100m.tif", 1, key)}), ("kiriの規則", (g["ls"], g["ls_a"], g["ls_b"]), {"EarthEnv": x, "kiri 500 m": q5("warm_1030"), "kiri 細かい版": ol.get("z17/kiri_slope_cloud_100m.tif", 1, key)}), ("VIIRS 昼すぎ", V, {"EarthEnv": x, "kiri 500 m": q5("warm_1200", "warm_1500"), "kiri 細かい版": ol.get("z17/kiri_slope_cloud_250m_early_afternoon.tif", 1, key)})):
            m = wood & np.isfinite(L + a + b + sum(M.values()))
            if m.sum() < 5000: continue
            for band, dv in B:
                D = {k: dv(np.where(m, v, 0), m) for k, v in {**M, "標高": z, "L": L, "a": a, "b": b}.items()}; k = m & np.isfinite(sum(D.values())); D = {n: v[k] - v[k].mean() for n, v in D.items()}; c = lambda u, v: float((u * v).mean() / np.sqrt((u * u).mean() * (v * v).mean())); r = c(D["a"], D["b"]); rs = lambda u: u - D["標高"] * (u * D["標高"]).mean() / (D["標高"] ** 2).mean(); R.append(dict(region=key, ref=ref, band=band, rel=max(2 * r / (1 + r), 1e-3), **{n: c(D[n], D["L"]) for n in ("標高", *M)}, **{"p " + n: c(rs(D[n]), rs(D["L"])) for n in M}))  # noqa: E731
        print("OUT", key, len(R), flush=True)
    R = pd.DataFrame(R); o += ["## 検証1：山の中の模様（学習に使っていない30山域、森林）", "", "|正解|細かさ|標高|EarthEnv 1 km|kiri 500 m|**kiri 細かい版**|細かい版−EarthEnv（95%区間）、上の山域|標高を引いた相関：EarthEnv|kiri 細かい版|", "|---|---|---:|---:|---:|---:|---|---:|---:|"]; F = lambda x: f"{x[0]:+.3f}（{x[1]:+.3f}〜{x[2]:+.3f}）、{x[3]}/{x[4]}"; pool = lambda d, n: np.average(d[n] / np.sqrt(d.rel), weights=d.rel)  # noqa: E731
    for (ref, band), d in R.groupby(["ref", "band"], sort=False): b = h.boot((d["kiri 細かい版"] - d["EarthEnv"]).to_numpy(), rng); res[f"1 {ref} {band}"] = b; o.append(f"|{ref}|{band}|" + "|".join(f"{pool(d, n):.2f}" for n in ("標高", "EarthEnv", "kiri 500 m", "kiri 細かい版")) + f"|{F(b)}|{pool(d, 'p EarthEnv'):.2f}|{pool(d, 'p kiri 細かい版'):.2f}|")
    o += ["", "相関は、正解の日付の2分割から雑音を補正した値。差は補正前の相関の山域平均。細かい版＝10:30は100 m版、昼すぎは250 m版。", ""]; R.round(4).to_csv("res/pattern.csv", index=False)


def amount(o, res, rng):
    import kyushu_month as km
    q, s, P, f_, r, w1, g, W, Hh, pw, ph, t = km.setup(); E, tr = ee(); lat, lon, z = s.lat.to_numpy(), s.lon.to_numpy(), s.z.to_numpy() / 1000; X = np.stack([at(e, tr, lon, lat) for e in E], 1); xm = X.mean(1); ok = np.isfinite(t).all(1) & np.isfinite(X).all(1); T = s["T"].to_numpy(); ky, hill = s.ky.to_numpy(), z >= .4; box = (s.lat.astype(int).astype(str) + "_" + s.lon.astype(int).astype(str)).to_numpy(); D = km.km(P, P); n = len(s); w = np.ones(int(ok.sum()))
    def loo(y, A, k):                                                                 # linear conversion, stations within 40 km left out; residuals of the training stations interpolated in the same way
        p, pi = np.full(n, np.nan), np.full(n, np.nan)
        for i in np.flatnonzero(k): u = k & (D[i] >= 40); c = np.linalg.lstsq(A[u], y[u], rcond=None)[0]; p[i] = A[i] @ c; pi[i] = p[i] + km.region(P[i:i + 1], P[u], (y - A @ c)[u], np.ones(int(u.sum())), 75, 1)[0]
        return p, pi
    e1, e2 = loo(T, np.stack([np.ones(n), xm, z], 1), ok); z1, z2 = loo(T, np.stack([np.ones(n), z], 1), ok); sea = np.clip(s.warm.to_numpy() + s.warm_high.to_numpy() * (f_ + g), 0, 1); wm, hm = (np.stack([km.sample(x, P) for x in Y], 1) for Y in (W, Hh)); base = wm + hm * (f_ + g)[:, None]; dl = np.array([np.median(((t - base) / hm)[ok & ~ky, m]) for m in range(6)]); rm = (t - base) / hm - dl; g1 = np.stack([km.field(P[ok], rm[ok, m], w, 75, 1, P) for m in range(6)], 1); Em = base + hm * (dl + g1); Em = np.clip(Em + (sea - Em.mean(1))[:, None], 0, 1)
    M1, M2, Z2 = np.full((n, 6), np.nan), np.full((n, 6), np.nan), np.full((n, 6), np.nan)
    for m in range(6): M1[:, m], M2[:, m] = loo(t[:, m], np.stack([np.ones(n), X[:, m], z], 1), ok); _, Z2[:, m] = loo(t[:, m], np.stack([np.ones(n), z], 1), ok)
    def boot(d, b, N=10000): u = np.unique(b); S, C = np.array([d[b == x].sum() for x in u]), np.array([(b == x).sum() for x in u]); i = rng.integers(0, len(u), (N, len(u))); v = S[i].sum(1) / C[i].sum(1); return float(d.mean()), *np.quantile(v, [.025, .975])
    S = {"衛星なし（標高＋まわりの目視の補間）": z2, "EarthEnv（目視に換算）": e1, "EarthEnv（換算＋同じ補間）": e2, "**kiri V1.7**": sea}; Q = {"衛星なし（標高＋まわりの目視の補間）": Z2, "EarthEnv（目視に換算）": M1, "EarthEnv（換算＋同じ補間）": M2, "**kiri V1.7**": Em}; al = np.ones(n, bool); G = (("全国", al), ("九州", ky), ("標高400 m以上", hill)); mae = lambda p, y, k: 100 * np.nanmean(abs(p - y)[k & ok]); zz = np.stack([np.ones(n), z, z ** 2, lat], 1); rs = lambda v, k: v[k] - zz[k] @ np.linalg.lstsq(zz[k], v[k], rcond=None)[0]  # noqa: E731
    o += [f"## 検証2：低い雲の量（目視の下層雲量、{int(ok.sum())}地点。40 km以内の地点を抜いた予測の誤差、ポイント）", "", "|方法|" + "|".join(f"5〜10月 {a}" for a, _ in G) + "|" + "|".join(f"月ごと {a}" for a, _ in G) + "|標高・緯度をそろえた相関（5〜10月）|", "|---|" + "---:|" * 7, *(f"|{k}|" + "|".join(f"{mae(S[k], T, m):.2f}" for _, m in G) + "|" + "|".join(f"{mae(Q[k], t, m):.2f}" for _, m in G) + f"|{np.corrcoef(rs(S[k], ok), rs(T, ok))[0, 1]:.2f}|" for k in S), ""]
    for a, k in G:
        k = k & ok; b1 = boot((abs(sea - T) - abs(e2 - T))[k] * 100, box[k]); b2 = boot((abs(Em - t) - abs(M2 - t)).mean(1)[k] * 100, box[k]); res[f"2 season {a}"], res[f"2 month {a}"] = b1, b2; o.append(f"- {a}（{int(k.sum())}地点）、kiri − EarthEnv（換算＋同じ補間）：5〜10月 {b1[0]:+.2f}（{b1[1]:+.2f}〜{b1[2]:+.2f}）、月ごと {b2[0]:+.2f}（{b2[1]:+.2f}〜{b2[2]:+.2f}）")
    raw = [np.corrcoef(v[ok], T[ok])[0, 1] for v in (xm, s.warm.to_numpy(), s.warm.to_numpy() + s.warm_high.to_numpy() * f_)]; o += ["", f"換算なしの地点間の相関（目視の下層雲量と）：EarthEnv {raw[0]:.2f}、kiri `warm` {raw[1]:.2f}、kiri V1.6の総量 {raw[2]:.2f}。平均：目視 {100 * T[ok].mean():.0f}%、EarthEnv {100 * xm[ok].mean():.0f}%", ""]


def dryness(o, res, rng):
    import rasterio as rio, kyushu_month as km
    D = pd.read_csv("dry.csv"); U = pd.read_csv(glob.glob("am/**/stations.csv", recursive=True)[0]); S = D[["id", "dry"]].merge(U[["id", "lat", "lon", "z"]], on="id"); E, t = ee(); S["ee"] = at(np.nanmean(E, 0), t, S.lon, S.lat) * 10; P = S[["lat", "lon"]].to_numpy()
    for n, p, b in (("warm", "kiri_slope_cloud_500m.tif", "warm"), ("total", "kiri_slope_cloud_500m_total_estimate.tif", "total_low_cloud_estimate")):
        with rio.open(f"z17/{p}") as r: a = r.read(r.descriptions.index(b) + 1); S[n] = km.sample(np.where(a == 65535, np.nan, a * 1e-3), P)
    S = S[(S.z >= 400)].dropna(); S["g"] = (S.lat // 2 * 1000 + S.lon // 2).astype(int); S = S[S.groupby("g").z.transform("size") >= 2].copy(); S["z"] /= 100; c = ["dry", "z", "ee", "warm", "total"]; S[c] -= S.groupby("g")[c].transform("mean"); MM = {"標高": ["z"], "標高＋EarthEnv": ["z", "ee"], "標高＋kiri `warm`": ["z", "warm"], "標高＋kiri 総量": ["z", "total"], "標高＋EarthEnv＋kiri `warm`": ["z", "ee", "warm"]}; G = S.g.unique(); O = pd.DataFrame({n: {g: float(((S[S.g == g].dry - S[S.g == g][k].to_numpy() @ np.linalg.lstsq(S[S.g != g][k].to_numpy(), S[S.g != g].dry.to_numpy(), rcond=None)[0]) ** 2).sum()) for g in G} for n, k in MM.items()}); i = rng.integers(0, len(G), (10000, len(G)))
    def ci(a, b): x = np.sqrt(O[a].to_numpy()[i].sum(1) / O[b].to_numpy()[i].sum(1)); return float(np.sqrt(O[a].sum() / O[b].sum())), *np.quantile(x, [.025, .975])
    o += [f"## 検証3：植物が受ける乾き（標高400 m以上の湿度計{len(S)}地点、{len(G)}区画、区画を抜いた予測の誤差）", "", "|モデル|誤差（kPa）|標高だけとの比（95%区間）|", "|---|---:|---|", *(f"|{n}|{np.sqrt(O[n].sum() / len(S)):.4f}|" + "{:.2f}（{:.2f}〜{:.2f}）|".format(*ci(n, "標高")) for n in MM), ""]
    for a, b in (("標高＋kiri `warm`", "標高＋EarthEnv"), ("標高＋kiri 総量", "標高＋EarthEnv"), ("標高＋EarthEnv＋kiri `warm`", "標高＋EarthEnv")): x = ci(a, b); res[f"3 {a} / {b}"] = x; o.append(f"- 誤差の比 {a} ÷ {b}：{x[0]:.3f}（{x[1]:.3f}〜{x[2]:.3f}）")
    o.append("")


def score():
    rng = np.random.default_rng(0); Path("res").mkdir(exist_ok=True); o = ["# EarthEnvの雲頻度とkiri V1.7の直接の比較", "", "手順：docs/EARTHENV_PLAN.md", ""]; res = {}
    for fn in (amount, dryness, pattern): fn(o, res, rng)
    v1 = res["1 CFMask 10 km以内"][1] > 0; v2, v3 = res["2 season 全国"][2] < 0, res["3 標高＋kiri `warm` / 標高＋EarthEnv"][2] < 1; o += ["## 判定", "", f"1. 山の中の模様：**{'kiriが良い' if v1 else '差は確かめられない'}**", f"2. 低い雲の量（5〜10月、全国）：**{'kiriが良い' if v2 else '差は確かめられない'}**（月ごと：{'kiriが良い' if res['2 month 全国'][2] < 0 else '差は確かめられない'}）", f"3. 乾き：**{'kiriが良い' if v3 else '差は確かめられない'}**"]; json.dump(res, open("res/verdict.json", "w"), ensure_ascii=False, indent=1, default=float); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o))


if __name__ == "__main__": crop(int(sys.argv[2])) if sys.argv[1] == "crop" else score()
