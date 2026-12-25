"""Deeper checks of the Stewartia summer-cloud differences (protocol: docs/STEWARTIA_VALIDATION_PLAN.md).

  s2 --chunk i/n   per tile: seasonal S2 cloud on the 60 m grid, elevation-matched background in the ERA5 cell,
                   and coordinate jitter within the stated uncertainty
  modis            EarthEnv MODIS (MCD09) June-August and December-February cloud frequency at the records
  stats            all tests; aggregates only (record coordinates are never written)
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stewartia_species as ss  # noqa: E402

SP, PAIRS, KEYS = ss.SP, ss.PAIRS, list(ss.SP)
NJIT = 200
SEASONS = {"jja": "cloud_JJA", "djf": "cloud_DJF"}
MONTHS = {"jja": (6, 7, 8), "djf": (12, 1, 2)}
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ------------------------------------------------------------------ helpers (raster)
def band_index(names, key):
    names = [n or "" for n in names]
    for i, n in enumerate(names):
        if n.lower() == key.lower():
            return i + 1
    for i, n in enumerate(names):
        if key.lower() in n.lower():
            return i + 1
    raise KeyError(f"{key} not in {names}")


def agg3(a, how="mean"):
    h, w = a.shape[0] // 3 * 3, a.shape[1] // 3 * 3
    a = a[:h, :w].reshape(h // 3, 3, w // 3, 3)
    return np.nansum(a, axis=(1, 3)) if how == "sum" else np.nanmean(a, axis=(1, 3))


def dem_on_grid(crs, transform, shape):
    """Copernicus GLO-90 warped onto the grid (NaN outside), as in scripts/s2_cloud.py."""
    import rasterio as rio
    from rasterio.warp import Resampling, reproject, transform_bounds
    h, w = shape
    west, south, east, north = transform_bounds(crs, "EPSG:4326", *rio.transform.array_bounds(h, w, transform))
    z = np.full(shape, np.nan, np.float32)
    for lo in range(int(np.floor(west)), int(np.floor(east)) + 1):
        for la in range(int(np.floor(south)), int(np.floor(north)) + 1):
            try:
                with rio.open(ss.glo90(lo, la)) as f:
                    tmp = np.full(shape, np.nan, np.float32)
                    reproject(rio.band(f, 1), tmp, dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
                              resampling=Resampling.bilinear)
            except Exception:  # noqa: BLE001  (sea-only 1-degree tiles do not exist)
                continue
            z = np.where(np.isfinite(tmp) & ~np.isfinite(z), tmp, z)
    return np.where((z > -100) & (z < 9000), z, np.nan)


# ------------------------------------------------------------------ stage: s2
def stage_s2(chunk: int, nchunks: int, out: Path):
    import rasterio as rio
    from affine import Affine
    from pyproj import Transformer
    out.mkdir(parents=True, exist_ok=True)
    d = ss.records()
    tiles = sorted(d.tile.unique())[chunk::nchunks]
    print("tiles", len(tiles), flush=True)
    rng = np.random.default_rng(7000 + chunk)
    rows, jits, jkeys = [], [], []
    for tile in tiles:
        g = d[d.tile == tile]
        dl = Path("cog") / tile
        r = subprocess.run(["gh", "run", "download", ss.SRC_RUN, "-n", f"jp-cog-{tile}", "-D", str(dl)], capture_output=True, text=True)
        f = glob.glob(str(dl / "*_s2cloud_20m.tif"))
        if r.returncode or not f:
            print("COG_MISSING", tile, r.stderr[:120], flush=True)
            continue
        with rio.open(f[0]) as s:
            names, crs, tr = list(s.descriptions), s.crs, s.transform

            def rd(key):
                a = s.read(band_index(names, key)).astype(np.float32)
                a[a == 65535] = np.nan
                return a
            nv60 = agg3(np.nan_to_num(rd("n_valid"), nan=0), "sum")
            snow60 = agg3(rd("snow_annual") / 1e4)
            fld = {k: agg3(rd(v) / 1e4) for k, v in SEASONS.items()}
        shutil.rmtree(dl, ignore_errors=True)
        t60 = Affine(tr.a * 3, tr.b, tr.c, tr.d, tr.e * 3, tr.f)
        H, W = nv60.shape
        z = dem_on_grid(crs, t60, (H, W))
        good = (nv60 >= 150) & (np.nan_to_num(snow60, nan=1.0) < .05)
        for k in fld:
            fld[k] = np.where(good, fld[k], np.nan).astype(np.float32)
        cols, rws = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
        lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(t60.c + cols * t60.a, t60.f + rws * t60.e)
        cell = np.floor((lat + 90) * 4).astype(np.int64) * 1440 + np.floor(np.mod(lon, 360) * 4).astype(np.int64)
        del cols, rws, lon, lat
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(g.lon.values, g.lat.values)
        ci = np.floor((x - t60.c) / t60.a).astype(int)
        ri = np.floor((y - t60.f) / t60.e).astype(int)
        cache = {}
        n0 = len(rows)
        for key, xi, yi, c_, r_, unc in zip(g.key, x, y, ci, ri, g.unc.astype(float)):
            if not (0 <= r_ < H and 0 <= c_ < W):
                continue
            cid = cell[r_, c_]
            if cid not in cache:
                m = (cell == cid) & np.isfinite(z)
                cache[cid] = (z[m], {k: fld[k][m] for k in fld})
            zz, ff = cache[cid]
            zp = float(z[r_, c_])
            band = np.abs(zz - zp) <= 100 if np.isfinite(zp) else np.zeros(len(zz), bool)
            row = dict(key=int(key), tile=tile, z_dem60=zp)
            for k in fld:
                fp = float(fld[k][r_, c_])
                bg = ff[k][band]
                bg = bg[np.isfinite(bg)]
                row[f"v60_{k}"] = fp
                row[f"bg_n_{k}"] = int(len(bg))
                if len(bg) >= 50 and np.isfinite(fp):
                    row[f"pct_{k}"] = float((bg < fp).mean() + .5 * (bg == fp).mean())
                    row[f"exp_{k}"] = float(bg.mean())
                    row[f"anom_{k}"] = fp - float(bg.mean())
            rows.append(row)
            if np.isfinite(unc) and 0 < unc <= 5000:      # uniform in the uncertainty disc (tile CRS is metric UTM)
                rr = unc * np.sqrt(rng.random(NJIT))
                th = rng.random(NJIT) * 2 * np.pi
                cj = np.floor((xi + rr * np.cos(th) - t60.c) / t60.a).astype(int)
                rj = np.floor((yi + rr * np.sin(th) - t60.f) / t60.e).astype(int)
                ok = (cj >= 0) & (cj < W) & (rj >= 0) & (rj < H)
                v = np.full(NJIT, np.nan, np.float32)
                v[ok] = fld["jja"][rj[ok], cj[ok]]
                jits.append(v)
                jkeys.append(int(key))
        print("tile", tile, "records", len(rows) - n0, "cells", len(cache), flush=True)
    pd.DataFrame(rows).to_csv(out / f"s2_{chunk}.csv", index=False)
    np.savez_compressed(out / f"jit_{chunk}.npz", keys=np.array(jkeys, np.int64),
                        vals=np.array(jits, np.float32).reshape(-1, NJIT))


# ------------------------------------------------------------------ stage: modis
def stage_modis(out: Path):
    import time

    import rasterio as rio
    import requests
    out.mkdir(parents=True, exist_ok=True)
    d = ss.records()
    files = {f["name"]: f for f in requests.get("https://api.figshare.com/v2/articles/1531955/files?page_size=100", timeout=60).json()}
    res = pd.DataFrame(dict(key=d.key.astype(int)))
    tmp = Path("ee_tmp.tif")
    for season, months in MONTHS.items():
        vals = []
        for m in months:
            f = files[f"MCD09_mean_{m:02d}.tif"]
            for k in range(3):
                try:
                    t0 = time.time()
                    with requests.get(f["download_url"], stream=True, timeout=(30, 600)) as r:
                        r.raise_for_status()
                        with open(tmp, "wb") as fh:
                            for chunk in r.iter_content(2 ** 22):
                                fh.write(chunk)
                    if tmp.stat().st_size != f["size"]:
                        raise IOError("size mismatch")
                    with rio.open(tmp) as src:
                        v = np.array([x[0] for x in src.sample(list(zip(d.lon, d.lat)))], float)
                        if src.nodata is not None:
                            v[v == src.nodata] = np.nan
                    vals.append(v / 10000.0)        # stored as frequency x 10000 (checked in the public benchmark)
                    print("EARTHENV ok", f["name"], f"{time.time() - t0:.0f}s", flush=True)
                    break
                except Exception as e:  # noqa: BLE001
                    print("EARTHENV_FAIL", f["name"], str(e)[:120], flush=True)
                    if k == 2:
                        raise
                finally:
                    tmp.unlink(missing_ok=True)
        res[f"ee_{season}"] = np.nanmean(np.vstack(vals), axis=0)
    print("modis medians", res.median(numeric_only=True).to_dict(), flush=True)
    res.to_csv(out / "modis.csv", index=False)


# ------------------------------------------------------------------ statistics
def q(b):
    b = np.asarray(b, float)
    b = b[np.isfinite(b)]
    if len(b) < 100:
        return np.nan, np.nan, np.nan
    return float(np.quantile(b, .025)), float(np.quantile(b, .975)), ss.pval(b)


def overall(s, a, b, var, n=ss.NBOOT):
    sub = s[s.species.isin([a, b])].dropna(subset=[var])
    na, nb = int((sub.species == a).sum()), int((sub.species == b).sum())
    if na < 5 or nb < 5:
        return dict(na=na, nb=nb, est=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    B = ss.species_means_boot(sub, var, n)
    lo, hi, p = q(B[:, KEYS.index(a)] - B[:, KEYS.index(b)])
    est = float(sub[sub.species == a][var].mean() - sub[sub.species == b][var].mean())
    return dict(na=na, nb=nb, est=est, lo=lo, hi=hi, p=p)


def strat(s, a, b, var, by=("block", "band")):
    rows = []
    for k, g in s.dropna(subset=[var]).groupby(list(by)):
        x, y = g[g.species == a][var], g[g.species == b][var]
        if len(x) and len(y):
            rows.append((k[0] if isinstance(k, tuple) else k, x.mean() - y.mean(), min(len(x), len(y))))
    if len(rows) < 3:
        return dict(strata=len(rows), blocks=len({r[0] for r in rows}), est=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    r = pd.DataFrame(rows, columns=["block", "diff", "w"])
    ub, bi = np.unique(r.block, return_inverse=True)
    Ws = ss.block_weights(len(ub))[:, bi] * r.w.to_numpy()[None, :]
    bs = (Ws @ r["diff"].to_numpy()) / Ws.sum(1)
    lo, hi, p = q(bs)
    return dict(strata=len(r), blocks=len(ub), records=int(r.w.sum()), est=float(np.average(r["diff"], weights=r.w)),
                lo=lo, hi=hi, p=p)


def fe_reg(s, var, elev=True, n=ss.NBOOT):
    """var ~ species + (z + z^2) + block fixed effects; block bootstrap of the species contrasts."""
    t = s.dropna(subset=[var, "z60"])
    t = t[t.groupby("block")[var].transform("size") >= 2]
    cols = [(t.species == KEYS[1]).astype(float), (t.species == KEYS[2]).astype(float)]
    if elev:
        zk = t.z60 / 1000.0
        cols += [zk, zk ** 2]
    M = pd.DataFrame(np.column_stack(cols + [t[var].astype(float)]), index=t.index)
    M = M - M.groupby(t.block.to_numpy()).transform("mean")
    Z = M.to_numpy()
    Xt, yt = Z[:, :-1], Z[:, -1]
    p = Xt.shape[1]
    ub, bi = np.unique(t.block.to_numpy(), return_inverse=True)
    A = np.zeros((len(ub), p, p))
    c = np.zeros((len(ub), p))
    np.add.at(A, bi, Xt[:, :, None] * Xt[:, None, :])
    np.add.at(c, bi, Xt * yt[:, None])
    beta = np.linalg.solve(A.sum(0), c.sum(0))
    W = ss.block_weights(len(ub), n)
    AA = np.einsum("rb,bij->rij", W, A)
    cc = W @ c
    ok = np.linalg.cond(AA) < 1e8
    bb = np.full((n, p), np.nan)
    bb[ok] = np.linalg.solve(AA[ok], cc[ok][..., None])[..., 0]

    def contrasts(v):
        return {(KEYS[0], KEYS[1]): -v[..., 0], (KEYS[0], KEYS[2]): -v[..., 1], (KEYS[1], KEYS[2]): v[..., 0] - v[..., 1]}
    pt, bs = contrasts(beta), contrasts(bb)
    out = {}
    for pr in PAIRS:
        lo, hi, pv = q(bs[pr])
        out[pr] = dict(est=float(pt[pr]), lo=lo, hi=hi, p=pv, n=int(len(t)), blocks=int(len(ub)), ok_share=float(ok.mean()))
    if elev:
        out["slope_per_100m_at_800m"] = float((beta[2] + 2 * beta[3] * 0.8) / 10)
    return out


def sym_point(s, a, b, var):
    rows = []
    for _, g in s.groupby("block"):
        x, y = g[g.species == a][var].dropna(), g[g.species == b][var].dropna()
        if len(x) and len(y):
            rows.append((x.mean() - y.mean(), min(len(x), len(y))))
    if len(rows) < 3:
        return np.nan
    r = np.array(rows)
    return float(np.average(r[:, 0], weights=r[:, 1]))


def fmt(r, k="est"):
    if not np.isfinite(r.get(k, np.nan)):
        return "–"
    lo, hi = r.get("lo", np.nan), r.get("hi", np.nan)
    ci = f"（{lo:+.3f}〜{hi:+.3f}）" if np.isfinite(lo) else ""
    return f"{r[k]:+.3f}{ci}"


def neg(r):
    return bool(np.isfinite(r.get("hi", np.nan)) and r["hi"] < 0)


def stage_stats(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    d = ss.records()
    s2 = pd.concat([pd.read_csv(f) for f in glob.glob("val/**/s2_*.csv", recursive=True)]).drop(columns=["tile"])
    ee = pd.read_csv(glob.glob("val/**/modis.csv", recursive=True)[0])
    d = d.merge(s2, on="key", how="left").merge(ee, on="key", how="left")
    d["band"] = np.floor(d.z60 / 200).astype(int)
    jk, jv = [], []
    for f in glob.glob("val/**/jit_*.npz", recursive=True):
        z = np.load(f)
        jk.append(z["keys"])
        jv.append(z["vals"])
    jk, jv = np.concatenate(jk), np.concatenate(jv)
    cov = {v: int(d[v].notna().sum()) for v in ("v60_jja", "v60_djf", "pct_jja", "anom_jja", "ee_jja", "ee_djf")}
    print("records", len(d), "coverage", cov, "jitter records", len(jk), flush=True)
    ALL = d
    U5 = d[(d.unc > 0) & (d.unc <= 5000)]
    U1 = d[(d.unc > 0) & (d.unc <= 1000)]
    rep = dict(coverage=cov, n=len(d), jitter_records=int(len(jk)))
    md = ["# ナツツバキ属3種：夏の雲の差の検証", "",
          "手順：docs/STEWARTIA_VALIDATION_PLAN.md（計算前に固定）。差はA−B、負＝Aの方が雲が少ない。区間は50 km区画のブートストラップ95%。", "",
          f"記録{len(d)}件。値のそろった数：{cov}。ずらし対象（5 km以内）{len(jk)}件。", ""]
    lab = {pr: f"{SP[pr[0]]}−{SP[pr[1]]}" for pr in PAIRS}

    # baseline on the 60 m variable
    md += ["## 基準（60 m格子の夏の雲頻度）", "", "|組|全記録：全体|全記録：同所|5 km以内：全体|5 km以内：同所|", "|---|---|---|---|---|"]
    rep["baseline"] = {}
    for a, b in PAIRS:
        r1, r2 = overall(ALL, a, b, "v60_jja"), ss.sympatric(ALL[ALL.species.isin([a, b])], a, b, "v60_jja")
        r3, r4 = overall(U5, a, b, "v60_jja"), ss.sympatric(U5[U5.species.isin([a, b])], a, b, "v60_jja")
        rep["baseline"][lab[(a, b)]] = dict(all=r1, all_sym=r2, u5=r3, u5_sym=r4)
        md.append(f"|{lab[(a, b)]}|{fmt(r1)}|{fmt(r2)}|{fmt(r3)}|{fmt(r4)}|")

    # V1: elevation and region
    md += ["", "## V1 標高・地域をそろえた比較", "",
           "|組|変数|V1a 区画×標高帯（層数）|V1b 区画内・標高なし|V1b 区画内・標高あり|", "|---|---|---|---|---|"]
    rep["V1"] = {}
    fe = {v: (fe_reg(ALL, v, elev=False), fe_reg(ALL, v, elev=True)) for v in ("v60_jja", "v60_djf", "ee_jja", "ee_djf")}
    for v, vl in (("v60_jja", "S2 夏"), ("v60_djf", "S2 冬（参考）")):
        for pr in PAIRS:
            st = strat(ALL, *pr, v)
            f0, f1 = fe[v][0][pr], fe[v][1][pr]
            rep["V1"].setdefault(v, {})[lab[pr]] = dict(strat=st, fe_noelev=f0, fe_elev=f1)
            md.append(f"|{lab[pr]}|{vl}|{fmt(st)}（{st['strata']}）|{fmt(f0)}|{fmt(f1)}|")
    md += ["", f"区画内の標高の効き（S2夏、800 m付近、100 mあたり）：{fe['v60_jja'][1]['slope_per_100m_at_800m']:+.4f}", ""]

    # V1c decomposition
    md += ["### V1c 分解（同じERA5格子・標高±100 mの周囲との比較）", "",
           "|組|期待値の差（場所と標高）|ずれの差（同じ高さの中）|順位の差|ずれの差・同所|", "|---|---|---|---|---|"]
    rep["V1c"] = {}
    for pr in PAIRS:
        e, an, pc = (overall(ALL, *pr, v) for v in ("exp_jja", "anom_jja", "pct_jja"))
        asy = ss.sympatric(ALL[ALL.species.isin(pr)], *pr, "anom_jja")
        rep["V1c"][lab[pr]] = dict(exp=e, anom=an, pct=pc, anom_sym=asy)
        md.append(f"|{lab[pr]}|{fmt(e)}|{fmt(an)}|{fmt(pc)}|{fmt(asy)}|")
    md += ["", "|種|期待値|ずれ|順位|", "|---|---|---|---|"]
    for k in KEYS:
        t = ALL[ALL.species == k]
        md.append(f"|{SP[k]}|{t.exp_jja.mean():.3f}|{t.anom_jja.mean():+.3f}|{t.pct_jja.mean():.3f}|")

    # V2: MODIS
    md += ["", "## V2 独立した衛星（MODIS、EarthEnv）", "", "|組|季節|全体|同所|V1a 区画×標高帯|V1b 区画内・標高あり|", "|---|---|---|---|---|---|"]
    rep["V2"] = {}
    for v, vl in (("ee_jja", "夏"), ("ee_djf", "冬（参考）")):
        for pr in PAIRS:
            o, sy, st, f1 = overall(ALL, *pr, v), ss.sympatric(ALL[ALL.species.isin(pr)], *pr, v), strat(ALL, *pr, v), fe[v][1][pr]
            rep["V2"].setdefault(v, {})[lab[pr]] = dict(overall=o, sym=sy, strat=st, fe_elev=f1)
            md.append(f"|{lab[pr]}|{vl}|{fmt(o)}|{fmt(sy)}|{fmt(st)}|{fmt(f1)}|")
    md += ["", "|種|MODIS夏|S2夏（60 m）|", "|---|---|---|"]
    for k in KEYS:
        t = ALL[ALL.species == k]
        md.append(f"|{SP[k]}|{t.ee_jja.mean():.3f}|{t.v60_jja.mean():.3f}|")
    rho = ALL[["ee_jja", "v60_jja"]].corr("spearman").iloc[0, 1]
    md += ["", f"記録地点でのMODIS夏とS2夏の順位相関：{rho:.2f}", ""]
    rep["V2"]["rho_ee_s2"] = float(rho)

    # V3: jitter
    md += ["## V3 座標をずらす（精度の円内で200回）", "", "|組|範囲|ずらし前|ずらし後の中央値（2.5〜97.5%）|負の割合|ずらし＋ブートストラップの区間|同所：中央値（負の割合）|",
           "|---|---|---|---|---:|---|---|"]
    rep["V3"] = {}
    kidx = {k: i for i, k in enumerate(jk)}
    for name, S in (("5 km以内", U5), ("1 km以内", U1)):
        S = S[S.key.isin(kidx)].copy()
        V = jv[[kidx[k] for k in S.key]]
        for pr in PAIRS:
            sub = S[S.species.isin(pr)]
            Vs = V[S.species.isin(pr).to_numpy()]
            ma, mb = (sub.species == pr[0]).to_numpy(), (sub.species == pr[1]).to_numpy()
            if ma.sum() < 5 or mb.sum() < 5:
                continue
            est_j = np.nanmean(Vs[ma], 0) - np.nanmean(Vs[mb], 0)
            sym_j, joint = [], []
            for j in range(NJIT):
                tj = sub.assign(vj=Vs[:, j])
                sym_j.append(sym_point(tj, *pr, "vj"))
                B = ss.species_means_boot(tj, "vj", 50)
                joint.append(B[:, KEYS.index(pr[0])] - B[:, KEYS.index(pr[1])])
            joint = np.concatenate(joint)
            joint = joint[np.isfinite(joint)]
            base = float(sub[ma].v60_jja.mean() - sub[mb].v60_jja.mean())
            sym_j = np.array(sym_j, float)
            r = dict(base=base, med=float(np.nanmedian(est_j)), lo=float(np.nanquantile(est_j, .025)), hi=float(np.nanquantile(est_j, .975)),
                     neg_share=float((est_j < 0).mean()), joint_lo=float(np.quantile(joint, .025)), joint_hi=float(np.quantile(joint, .975)),
                     sym_med=float(np.nanmedian(sym_j)) if np.isfinite(sym_j).any() else np.nan,
                     sym_neg=float((sym_j[np.isfinite(sym_j)] < 0).mean()) if np.isfinite(sym_j).any() else np.nan,
                     nan_share=float(np.isnan(Vs).mean()), na=int(ma.sum()), nb=int(mb.sum()))
            rep["V3"].setdefault(name, {})[lab[pr]] = r
            sy = f"{r['sym_med']:+.3f}（{r['sym_neg']:.2f}）" if np.isfinite(r["sym_med"]) else "–"
            md.append(f"|{lab[pr]}|{name}（{r['na']}・{r['nb']}）|{base:+.3f}|{r['med']:+.3f}（{r['lo']:+.3f}〜{r['hi']:+.3f}）|{r['neg_share']:.2f}|"
                      f"{r['joint_lo']:+.3f}〜{r['joint_hi']:+.3f}|{sy}|")

    # V4, V5
    md += ["", "## V4 植栽の混入（標高300 m以上だけ）・V5 記録の種類", "", "|組|条件|n（A・B）|全体|同所|V1a 区画×標高帯|", "|---|---|---|---|---|---|"]
    rep["V4"], rep["V5"] = {}, {}
    conds = {"300 m以上": ALL[ALL.z60 >= 300], "観察記録": ALL[ALL.basis == "HUMAN_OBSERVATION"],
             "標本記録": ALL[ALL.basis == "PRESERVED_SPECIMEN"]}
    for cname, S in conds.items():
        for pr in PAIRS:
            o, sy, st = overall(S, *pr, "v60_jja"), ss.sympatric(S[S.species.isin(pr)], *pr, "v60_jja"), strat(S, *pr, "v60_jja")
            (rep["V4"] if cname == "300 m以上" else rep["V5"]).setdefault(cname, {})[lab[pr]] = dict(overall=o, sym=sy, strat=st)
            md.append(f"|{lab[pr]}|{cname}|{o['na']}・{o['nb']}|{fmt(o)}|{fmt(sy)}|{fmt(st)}|")
    top = ALL.dataset.value_counts().head(5)
    md += ["", "大きいデータセット上位5つ（記録数）：" + "、".join(f"{i + 1}位 {n}件" for i, n in enumerate(top.values)), "",
           "|組|1つずつ除いたときの全体差（最小〜最大）|すべて負|", "|---|---|---|"]
    rep["V5"]["lodo"] = {}
    for pr in PAIRS:
        ests = []
        for ds in top.index:
            S = ALL[(ALL.dataset != ds) & ALL.species.isin(pr)].dropna(subset=["v60_jja"])
            ests.append(float(S[S.species == pr[0]].v60_jja.mean() - S[S.species == pr[1]].v60_jja.mean()))
        rep["V5"]["lodo"][lab[pr]] = ests
        md.append(f"|{lab[pr]}|{min(ests):+.3f}〜{max(ests):+.3f}|{'はい' if max(ests) < 0 else 'いいえ'}|")
    md += ["", "種ごとの記録の種類：" + "；".join(
        f"{SP[k]} " + "、".join(f"{b} {n}" for b, n in ALL[ALL.species == k].basis.value_counts().items()) for k in KEYS), ""]

    # verdict
    md += ["## 判定（計算前に決めた基準）", "", "|組|P1 層別|P2 区画内回帰|P3 MODIS|P4 ずらし|P5 300 m以上|P6 記録の種類|判定|", "|---|---|---|---|---|---|---|---|"]
    rep["verdict"] = {}
    for pr in PAIRS:
        L = lab[pr]
        P = dict(P1=neg(rep["V1"]["v60_jja"][L]["strat"]), P2=neg(rep["V1"]["v60_jja"][L]["fe_elev"]),
                 P3=neg(rep["V2"]["ee_jja"][L]["fe_elev"]),
                 P4=bool(rep["V3"].get("5 km以内", {}).get(L, {}).get("neg_share", 0) >= .95),
                 P5=neg(rep["V4"]["300 m以上"][L]["overall"]),
                 P6=neg(rep["V5"]["観察記録"][L]["overall"]) and max(rep["V5"]["lodo"][L]) < 0)
        v = "頑健" if all(P.values()) else ("一部頑健" if P["P1"] or P["P2"] else "頑健でない")
        rep["verdict"][L] = dict(P, verdict=v)
        md.append(f"|{L}|" + "|".join("○" if P[k] else "×" for k in ("P1", "P2", "P3", "P4", "P5", "P6")) + f"|{v}|")
    (out / "README.md").write_text("\n".join(md) + "\n")
    json.dump(rep, open(out / "validation.json", "w"), ensure_ascii=False, indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o))
    print("\n".join(md), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["s2", "modis", "stats"])
    ap.add_argument("--chunk", default="0/1")
    ap.add_argument("--out", default="val_out")
    a = ap.parse_args()
    if a.stage == "s2":
        i, n = (int(x) for x in a.chunk.split("/"))
        stage_s2(i, n, Path(a.out))
    elif a.stage == "modis":
        stage_modis(Path(a.out))
    else:
        stage_stats(Path(a.out))


if __name__ == "__main__":
    main()
