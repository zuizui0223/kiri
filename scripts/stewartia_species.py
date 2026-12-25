"""Do the three Stewartia species respond differently? (protocol: docs/STEWARTIA_SPECIES_PLAN.md)

Run from the frozen MCI checkout (PYTHONPATH=frozen). Writes aggregates only; record coordinates stay private.
"""
from __future__ import annotations

import glob
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

SP = {"pseudocamellia": "ナツツバキ", "monadelpha": "ヒメシャラ", "serrata": "ヒコサンヒメシャラ"}
PAIRS = [("pseudocamellia", "monadelpha"), ("pseudocamellia", "serrata"), ("monadelpha", "serrata")]
SUBSETS = {"unc<=1km": lambda d: (d.unc > 0) & (d.unc <= 1000), "unc<=5km": lambda d: (d.unc > 0) & (d.unc <= 5000),
           "all": lambda d: pd.Series(True, index=d.index)}
VARS = {"pct60": "雲頻度の順位（周囲比、0.5＝同じ）", "s2_jja": "夏の雲頻度（6〜8月）", "s2_djf": "冬の雲頻度（12〜2月）",
        "mci_annual": "雲中頻度MCI（年）", "mci_jja": "MCI（夏）", "mci_djf": "MCI（冬）", "tpi500": "地形位置（m、正＝尾根）",
        "z60": "標高（m）"}
RNG = np.random.default_rng(20261224)
SRC_RUN = "50450289907"
NBOOT = 10000


def glo90(w, s):
    n = f"Copernicus_DSM_COG_30_{'N' if s >= 0 else 'S'}{abs(s):02d}_00_{'E' if w >= 0 else 'W'}{abs(w):03d}_00_DEM"
    return f"https://copernicus-dem-90m.s3.amazonaws.com/{n}/{n}.tif"


def blocks(d, km=50):
    from pyproj import Transformer
    x, y = Transformer.from_crs(4326, 6933, always_xy=True).transform(d.lon.values, d.lat.values)
    return np.floor(x / (km * 1000)).astype(int) * 100000 + np.floor(y / (km * 1000)).astype(int)


# ------------------------------------------------------------------ records
def records() -> pd.DataFrame:
    rec = pd.read_csv(glob.glob("rec/**/points.csv", recursive=True)[0])
    parts = [pd.read_csv(f) for f in glob.glob("pts/**/*_points.csv", recursive=True)]
    ex = pd.concat(parts).sort_values("edge_m").drop_duplicates("key", keep="last")
    d = rec.merge(ex, on="key", how="inner")
    d = d[np.isfinite(d.f60) & np.isfinite(d.z60)].copy()
    d["lat3"], d["lon3"] = d.lat.round(3), d.lon.round(3)
    d = d.drop_duplicates(["species", "lat3", "lon3"]).reset_index(drop=True)
    d["block"] = blocks(d)
    print("records", len(d), d.species.value_counts().to_dict(), flush=True)
    return d


def seasonal_s2(d: pd.DataFrame) -> pd.DataFrame:
    import rasterio as rio
    from pyproj import Transformer
    d["s2_jja"], d["s2_djf"] = np.nan, np.nan
    for tile, g in d.groupby("tile"):
        dl = Path("cog") / tile
        r = subprocess.run(["gh", "run", "download", SRC_RUN, "-n", f"jp-cog-{tile}", "-D", str(dl)], capture_output=True, text=True)
        f = glob.glob(str(dl / "*_s2cloud_20m.tif"))
        if r.returncode or not f:
            print("COG_MISSING", tile, r.stderr[:120], flush=True)
            continue
        with rio.open(f[0]) as s:
            names = list(s.descriptions)
            x, y = Transformer.from_crs(4326, s.crs, always_xy=True).transform(g.lon.values, g.lat.values)
            for band, col in (("cloud_JJA", "s2_jja"), ("cloud_DJF", "s2_djf")):
                b = names.index(band) + 1
                vals = []
                for xi, yi in zip(x, y):
                    row, cc = s.index(xi, yi)
                    w = s.read(b, window=((row - 1, row + 2), (cc - 1, cc + 2)), boundless=True, fill_value=65535).astype(float)
                    w[w == 65535] = np.nan
                    vals.append(np.nanmean(w) / 10000 if np.isfinite(w).any() else np.nan)
                d.loc[g.index, col] = vals
        shutil.rmtree(dl, ignore_errors=True)
    return d


def mci(d: pd.DataFrame) -> pd.DataFrame:
    from scripts.mci_pilot import load_climatology, point_layers   # frozen code
    for f in glob.glob("acc/**/*.npz", recursive=True):
        if Path(f).parent != Path("acc"):
            shutil.move(f, Path("acc") / Path(f).name)
    v = point_layers(load_climatology("acc"), d.lon.to_numpy(float), d.lat.to_numpy(float), d.z60.to_numpy(float))
    d["mci_annual"] = np.asarray(v["cif_annual"], float)
    d["mci_jja"] = np.nanmean([np.asarray(v[f"cif_{m:02d}"], float) for m in (6, 7, 8)], axis=0)
    d["mci_djf"] = np.nanmean([np.asarray(v[f"cif_{m:02d}"], float) for m in (12, 1, 2)], axis=0)
    return d


def tpi(d: pd.DataFrame, radius_m=500) -> pd.DataFrame:
    import rasterio as rio
    from rasterio.windows import from_bounds
    d["tpi500"] = np.nan
    key = np.floor(d.lon).astype(int).astype(str) + "_" + np.floor(d.lat).astype(int).astype(str)
    for k, g in d.groupby(key):
        w, s = (int(x) for x in k.split("_"))
        try:
            with rio.open(glo90(w, s)) as src:
                for i, r in g.iterrows():
                    dy = radius_m / 111000.0
                    dx = dy / np.cos(np.radians(r.lat))
                    win = from_bounds(r.lon - dx, r.lat - dy, r.lon + dx, r.lat + dy, src.transform).round_offsets().round_lengths()
                    z = src.read(1, window=win, boundless=True, fill_value=-9999).astype(float)
                    z[z < -500] = np.nan
                    yy, xx = np.mgrid[0:z.shape[0], 0:z.shape[1]]
                    cy, cx = (z.shape[0] - 1) / 2, (z.shape[1] - 1) / 2
                    disk = ((yy - cy) / max(cy, 1)) ** 2 + ((xx - cx) / max(cx, 1)) ** 2 <= 1
                    if np.isfinite(z[disk]).sum() >= 10:
                        d.loc[i, "tpi500"] = r.z60 - np.nanmean(z[disk])
        except Exception as e:  # noqa: BLE001
            print("DEM_FAIL", k, str(e)[:80], flush=True)
    return d


# ------------------------------------------------------------------ statistics
def block_weights(nb: int, n=NBOOT) -> np.ndarray:
    """Bootstrap multiplicities of blocks: n resamples x nb blocks."""
    idx = RNG.integers(0, nb, (n, nb))
    W = np.zeros((n, nb))
    np.add.at(W, (np.repeat(np.arange(n), nb), idx.ravel()), 1)
    return W


def species_means_boot(sub: pd.DataFrame, var: str, n=NBOOT):
    """Bootstrap distribution of each species' mean of var, resampling 50 km blocks."""
    t = sub.dropna(subset=[var])
    blks = np.unique(t.block)
    bi = {b: i for i, b in enumerate(blks)}
    S = np.zeros((len(blks), len(SP)))
    C = np.zeros((len(blks), len(SP)))
    for j, k in enumerate(SP):
        g = t[t.species == k]
        for b, v in zip(g.block, g[var]):
            S[bi[b], j] += v
            C[bi[b], j] += 1
    W = block_weights(len(blks), n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W @ S) / (W @ C)          # n x species, NaN where a species is absent from a resample


def pval(b):
    if len(b) < 100:
        return np.nan
    return float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def sympatric(d, a, b, var):
    rows = []
    for blk, g in d.groupby("block"):
        x, y = g[g.species == a][var].dropna(), g[g.species == b][var].dropna()
        if len(x) and len(y):
            rows.append((blk, x.mean() - y.mean(), min(len(x), len(y))))
    if len(rows) < 3:
        return dict(blocks=len(rows), est=np.nan, lo=np.nan, hi=np.nan)
    r = pd.DataFrame(rows, columns=["block", "diff", "w"])
    est = float(np.average(r["diff"], weights=r.w))
    W = block_weights(len(r)) * r.w.to_numpy()[None, :]
    bs = (W @ r["diff"].to_numpy()) / W.sum(1)
    return dict(blocks=len(r), records=int(r.w.sum()), est=est, lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)),
                p=pval(np.array(bs)))


def main():
    out = Path("res")
    out.mkdir(exist_ok=True)
    d = records()
    d = tpi(mci(seasonal_s2(d)))
    print("coverage", {v: int(d[v].notna().sum()) for v in VARS}, flush=True)
    rep = {}
    md = ["# ナツツバキ属3種の応答の違い", "",
          "手順：docs/STEWARTIA_SPECIES_PLAN.md（計算前に固定）。区間は50 km区画のブートストラップ1万回の95%。"
          "T1のpct60（1 km以内）は既に種ごとの値を見ていたため確認的ではない。T2・T3は未見。", ""]
    for sname, fn in SUBSETS.items():
        s = d[fn(d)]
        rep[sname] = {}
        md += [f"## {sname}", "", "|軸|" + "|".join(f"{SP[k]}（n）" for k in SP) + "|", "|---|" + "---|" * len(SP)]
        for v, lab in VARS.items():
            cells = []
            B = species_means_boot(s, v)
            for j, k in enumerate(SP):
                t = s[s.species == k][v].dropna()
                if len(t) < 5:
                    cells.append(f"–（{len(t)}）")
                    continue
                bj = B[:, j][np.isfinite(B[:, j])]
                cells.append(f"{t.mean():.3f}（{np.quantile(bj, .025):.3f}〜{np.quantile(bj, .975):.3f}、{len(t)}）")
            md.append(f"|{lab}|" + "|".join(cells) + "|")
        md += ["", "|軸|組|全体の差 A−B（95%区間）|p|同所の区画|同所の差 A−B（95%区間）|", "|---|---|---|---:|---:|---|"]
        t1 = []
        keys = list(SP)
        for v, lab in VARS.items():
            for a, b in PAIRS:
                sub = s[s.species.isin([a, b])].dropna(subset=[v])
                na, nb = (sub.species == a).sum(), (sub.species == b).sum()
                if na < 5 or nb < 5:
                    continue
                B = species_means_boot(sub, v)
                bs = B[:, keys.index(a)] - B[:, keys.index(b)]
                bs = bs[np.isfinite(bs)]
                est = sub[sub.species == a][v].mean() - sub[sub.species == b][v].mean()
                sy = sympatric(sub, a, b, v)
                row = dict(var=v, a=a, b=b, na=int(na), nb=int(nb), est=float(est), lo=float(np.quantile(bs, .025)),
                           hi=float(np.quantile(bs, .975)), p=pval(bs), sym=sy)
                rep[sname].setdefault("pairs", []).append(row)
                if v == "pct60":
                    t1.append(row)
                sy_txt = (f"{sy['est']:+.3f}（{sy['lo']:+.3f}〜{sy['hi']:+.3f}）" if np.isfinite(sy["est"]) else "–")
                md.append(f"|{lab}|{SP[a]}−{SP[b]}|{est:+.3f}（{row['lo']:+.3f}〜{row['hi']:+.3f}）|{row['p']:.3f}|"
                          f"{sy['blocks']}|{sy_txt}|")
        if t1:
            adj = holm([r["p"] for r in t1])
            md += ["", "pct60の3組のHolm補正p：" + "、".join(f"{SP[r['a']]}−{SP[r['b']]} {p:.3f}" for r, p in zip(t1, adj)), ""]
    (out / "README.md").write_text("\n".join(md))
    json.dump(rep, open(out / "species.json", "w"), ensure_ascii=False, indent=1, default=float)
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
