"""Does summer cloud separate the Stewartia species beyond temperature and precipitation? (docs/STEWARTIA_CLIMATE_PLAN.md)

  sample   CHELSA V2.1 1981-2010 monthly climatologies at the records -> clim/climate.csv (key + values, no coordinates)
  stats    C1-C3; aggregates only
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stewartia_elevation as se  # noqa: E402
import stewartia_species as ss  # noqa: E402
import stewartia_validation as sv  # noqa: E402

SP, PAIRS, KEYS = ss.SP, ss.PAIRS, list(ss.SP)
LAB = se.LAB
BASES = ["https://os.zhdk.cloud.switch.ch/chelsav2/GLOBAL/climatologies/1981-2010",
         "https://os.zhdk.cloud.switch.ch/envicloud/chelsa/chelsa_V2/GLOBAL/climatologies/1981-2010"]
CLIM = ["tas_jja", "tas_djf", "pr_jja", "pr_djf"]
NAMES = {"tas_jja": "夏の気温（℃）", "tas_djf": "冬の気温（℃）", "pr_jja": "夏の降水（mm）", "pr_djf": "冬の降水（mm）",
         "hurs": "夏の湿度（%）", "v60_jja": "S2夏の雲", "ee_jja": "MODIS夏の雲"}


# ------------------------------------------------------------------ sample
def fetch_sample(rel, lon, lat):
    """Download one CHELSA GeoTIFF whole (trying both bucket paths), sample at points, apply scale/offset, delete."""
    import rasterio as rio
    import requests
    tmp = Path("chelsa_tmp.tif")
    for base in BASES:
        url = f"{base}/{rel}"
        for k in range(3):
            try:
                t0 = time.time()
                with requests.get(url, stream=True, timeout=(30, 900)) as r:
                    if r.status_code == 404:
                        raise FileNotFoundError(url)
                    r.raise_for_status()
                    with open(tmp, "wb") as fh:
                        for chunk in r.iter_content(2 ** 22):
                            fh.write(chunk)
                with rio.open(tmp) as src:
                    raw = np.array([x[0] for x in src.sample(list(zip(lon, lat)))], float)
                    if src.nodata is not None:
                        raw[raw == src.nodata] = np.nan
                    sc, off = src.scales[0], src.offsets[0]
                v = raw * sc + off
                print("CHELSA ok", rel, f"{time.time() - t0:.0f}s", f"{tmp.stat().st_size / 1e6:.0f} MB", "scale", sc, "offset", off,
                      "raw median", np.nanmedian(raw), flush=True)
                return v, np.nanmedian(raw), (sc, off)
            except FileNotFoundError:
                print("CHELSA 404", url, flush=True)
                break
            except Exception as e:  # noqa: BLE001
                print("CHELSA_FAIL", url, str(e)[:120], flush=True)
            finally:
                tmp.unlink(missing_ok=True)
    return None, None, None


def to_units(var, v, med_raw, so):
    """CHELSA stores integers; use the file's scale/offset, else the documented encodings (checked against the medians)."""
    sc, off = so
    if (sc, off) != (1.0, 0.0):
        x = v
    elif var == "tas":
        x = v / 10.0 - 273.15
    elif var == "pr":
        x = v / 100.0
    else:
        x = v / 100.0 if med_raw > 200 else v
    if var == "tas" and np.nanmedian(x) > 150:          # still in kelvin
        x = x - 273.15
    return x


def stage_sample():
    out = Path("clim")
    out.mkdir(exist_ok=True)
    d = ss.records()
    lon, lat = d.lon.to_numpy(float), d.lat.to_numpy(float)
    res = pd.DataFrame(dict(key=d.key.astype(int)))
    meta = {}
    for var in ("tas", "pr"):
        for season, months in (("jja", (6, 7, 8)), ("djf", (12, 1, 2))):
            vals = []
            for m in months:
                v, med, so = fetch_sample(f"{var}/CHELSA_{var}_{m:02d}_1981-2010_V.2.1.tif", lon, lat)
                if v is None:
                    raise SystemExit(f"missing {var} {m}")
                vals.append(to_units(var, v, med, so))
                meta[f"{var}_{m:02d}"] = dict(raw_median=float(med), scale=so[0], offset=so[1])
            a = np.vstack(vals)
            res[f"{var}_{season}"] = a.mean(0) if var == "tas" else a.sum(0)       # pr: monthly totals summed over the season
    hv = []
    for m in (6, 7, 8):
        v, med, so = fetch_sample(f"hurs/CHELSA_hurs_{m:02d}_1981-2010_V.2.1.tif", lon, lat)
        if v is None:
            break
        hv.append(to_units("hurs", v, med, so))
    if len(hv) == 3:
        res["hurs"], meta["hurs_source"] = np.mean(hv, 0), "monthly hurs 06-08"
    else:
        v, med, so = fetch_sample("bio/CHELSA_hurs_mean_1981-2010_V.2.1.tif", lon, lat)
        res["hurs"], meta["hurs_source"] = (to_units("hurs", v, med, so) if v is not None else np.nan), "annual hurs_mean"
    meta["medians"] = res.drop(columns="key").median().to_dict()
    print("CLIMATE medians", meta["medians"], meta["hurs_source"], flush=True)
    res.to_csv(out / "climate.csv", index=False)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=float))


# ------------------------------------------------------------------ stats
def partial(d, var, covs):
    t = d.dropna(subset=[var, "z60"] + covs)
    t = t[t.groupby("block")[var].transform("size") >= 2]
    zk = t.z60 / 1000.0
    cols = [(t.species == KEYS[1]).astype(float), (t.species == KEYS[2]).astype(float), zk, zk ** 2]
    cols += [(t[c] - t[c].mean()) / t[c].std() for c in covs]
    M = pd.DataFrame(np.column_stack(cols + [t[var].astype(float)]), index=t.index)
    M = M - M.groupby(t.block.to_numpy()).transform("mean")
    Z = M.to_numpy()
    beta, bb, nb = se.boot_ols(Z[:, :-1], Z[:, -1], t.block.to_numpy())
    con = lambda v: {(KEYS[0], KEYS[1]): -v[..., 0], (KEYS[0], KEYS[2]): -v[..., 1], (KEYS[1], KEYS[2]): v[..., 0] - v[..., 1]}  # noqa: E731
    pt, bs = con(beta), con(bb)
    out = {}
    for pr in PAIRS:
        lo, hi, p = sv.q(bs[pr])
        out[pr] = dict(est=float(pt[pr]), lo=lo, hi=hi, p=p, n=int(len(t)), blocks=nb)
    return out


def cv_loss(X, y, groups, reps=20, k=5, seed=11):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ug, gi = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    L = np.zeros(len(y))
    for _ in range(reps):
        fold = rng.integers(0, k, len(ug))[gi]
        p = np.full(len(y), y.mean())
        for f in range(k):
            te = fold == f
            if not te.any() or len(np.unique(y[~te])) < 2:
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(C=10.0, max_iter=5000)).fit(X[~te], y[~te])
            p[te] = m.predict_proba(X[te])[:, 1]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        L += -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return L / reps


def added_value(d, a, b, base, extra):
    """Out-of-fold log-loss difference (base+extra minus base); negative = extra helps. Block bootstrap of the mean."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    feats = base + extra
    t = d[d.species.isin([a, b])].dropna(subset=[c for c in feats if c != "z2"] + ["z60"]).copy()
    t["z2"] = (t.z60 / 1000.0) ** 2
    y = (t.species == a).to_numpy(float)
    g = t.block.to_numpy()
    L0 = cv_loss(t[base].to_numpy(float), y, g)
    L1 = cv_loss(t[feats].to_numpy(float), y, g)
    dl = L1 - L0
    ub, bi = np.unique(g, return_inverse=True)
    W = ss.block_weights(len(ub))
    bs = (W @ np.bincount(bi, dl, len(ub))) / (W @ np.bincount(bi, minlength=len(ub)))
    lo, hi, p = sv.q(bs)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=10.0, max_iter=5000)).fit(t[feats].to_numpy(float), y)
    coef = dict(zip(feats, m[-1].coef_[0].round(3).tolist()))
    null = float(-(y * np.log(y.mean()) + (1 - y) * np.log(1 - y.mean())).mean())
    return dict(n=int(len(t)), na=int(y.sum()), est=float(dl.mean()), lo=lo, hi=hi, p=p, L0=float(L0.mean()), L1=float(L1.mean()),
                null=null, coef=coef)


def stage_stats():
    out = Path("res")
    out.mkdir(exist_ok=True)
    d = se.load().merge(pd.read_csv("clim/climate.csv"), on="key", how="left")
    meta = json.loads(Path("clim/meta.json").read_text())
    cov = {v: int(d[v].notna().sum()) for v in CLIM + ["hurs", "v60_jja", "ee_jja"]}
    print("coverage", cov, flush=True)
    rep = dict(coverage=cov, meta=meta)
    md = ["# 雲は気温・降水を超えて種を分けるか", "",
          "手順：docs/STEWARTIA_CLIMATE_PLAN.md（計算前に固定）。気候はCHELSA V2.1（1981〜2010年、約1 km）。差はA−B。区間は50 km区画のブートストラップ95%。", "",
          f"値のそろった数：{cov}。湿度：{meta['hurs_source']}。記録地点の中央値：" +
          "、".join(f"{NAMES[k]} {v:.1f}" for k, v in meta["medians"].items() if k in NAMES), ""]

    # C1
    md += ["## C1 同じ標高・同じ場所での気候の違い", "", "|変数|組|種の平均（A・B）|同区画・±25 m対|10 km・±50 m対|", "|---|---|---|---|---|"]
    rep["C1"] = {}
    for v in CLIM + ["hurs"]:
        for pr in PAIRS:
            ra, rb = se.pair_match(d, *pr, v, 25), se.pair_match(d, *pr, v, 50, dmax_km=10)
            ma, mb = d[d.species == pr[0]][v].mean(), d[d.species == pr[1]][v].mean()
            rep["C1"].setdefault(v, {})[LAB[pr]] = dict(e2a=ra, e2b=rb, mean_a=float(ma), mean_b=float(mb))
            md.append(f"|{NAMES[v]}|{LAB[pr]}|{ma:.2f}・{mb:.2f}|{sv.fmt(ra)}|{sv.fmt(rb)}|")
    md.append("")

    # C2
    md += ["## C2 気候をそろえても雲の差は残るか（区画の固定効果＋標高²）", "", "|雲|組|標高だけ|＋気温・降水|＋気温・降水・湿度|", "|---|---|---|---|---|"]
    rep["C2"] = {}
    for v in ("v60_jja", "ee_jja"):
        r0, r1, r2 = partial(d, v, []), partial(d, v, CLIM), partial(d, v, CLIM + ["hurs"])
        for pr in PAIRS:
            rep["C2"].setdefault(v, {})[LAB[pr]] = dict(elev=r0[pr], clim=r1[pr], clim_hurs=r2[pr])
            md.append(f"|{NAMES[v]}|{LAB[pr]}|{sv.fmt(r0[pr])}|{sv.fmt(r1[pr])}|{sv.fmt(r2[pr])}|")
    md.append("")

    # C3
    base = ["z60", "z2"] + CLIM
    models = {"気候＋S2雲 vs 気候": (base, ["v60_jja"]),
              "気候＋湿度＋S2雲 vs 気候＋湿度": (base + ["hurs"], ["v60_jja"]),
              "気候＋MODIS雲 vs 気候": (base, ["ee_jja"]),
              "S2雲＋標高＋気候 vs S2雲＋標高（逆向き）": (["z60", "z2", "v60_jja"], CLIM)}
    md += ["## C3 2種を見分ける力（交差検証の対数損失の差、負＝足した変数で良くなる）", "",
           "|組|比較|差（95%区間）|損失：なし→あり（予測なし）|S2雲の係数（全体あてはめ、標準化）|", "|---|---|---|---|---|"]
    rep["C3"] = {}
    for pr in PAIRS:
        for name, (b0, ex) in models.items():
            r = added_value(d, *pr, b0, ex)
            rep["C3"].setdefault(LAB[pr], {})[name] = r
            md.append(f"|{LAB[pr]}|{name}|{r['est']:+.4f}（{r['lo']:+.4f}〜{r['hi']:+.4f}）|{r['L0']:.3f}→{r['L1']:.3f}（{r['null']:.3f}）|"
                      f"{r['coef'].get('v60_jja', r['coef'].get('ee_jja', float('nan'))):+.3f}|")
    md.append("")

    nh = LAB[PAIRS[0]]
    c2 = sv.neg(rep["C2"]["v60_jja"][nh]["clim"])
    c3 = bool(np.isfinite(rep["C3"][nh]["気候＋S2雲 vs 気候"]["hi"]) and rep["C3"][nh]["気候＋S2雲 vs 気候"]["hi"] < 0)
    verdict = "雲は気温・降水を超えて種を分ける" if c2 and c3 else ("一部" if c2 or c3 else "気温・降水で説明できる")
    rep["verdict"] = dict(C2=c2, C3=c3, verdict=verdict)
    md += ["## 判定（ナツツバキ−ヒメシャラ、S2夏）", "", f"C2：{'○' if c2 else '×'}　C3：{'○' if c3 else '×'}　→ **{verdict}**", ""]
    (out / "README.md").write_text("\n".join(md) + "\n")
    json.dump(rep, open(out / "climate.json", "w"), ensure_ascii=False, indent=1,
              default=lambda o: float(o) if np.isscalar(o) else str(o))
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    {"sample": stage_sample, "stats": stage_stats}[sys.argv[1]]()
