"""Kyushu mountain pilot: Sentinel-2 L2A scene-classification (SCL) cloud frequency at 20 m.

  python -m scripts.s2_cloud inventory --out results/s2/inventory
  python -m scripts.s2_cloud accumulate --inventory results/s2/inventory/scenes.csv --tile 52SDD --out results/s2/tiles

No scene-level cloud filter is applied: cloudy scenes are the signal.
SCL classes: 0 no data, 1 saturated/defective, 2 dark/topographic shadow, 3 cloud shadow, 4 vegetation,
5 not vegetated, 6 water, 7 unclassified, 8 cloud medium prob., 9 cloud high prob., 10 thin cirrus, 11 snow/ice.
Valid observation = classes 2-11. Cloud = 8 or 9. Cirrus (10) is counted separately, not as cloud.
"""
import argparse
import json
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests

STAC = "https://earth-search.aws.element84.com/v1/search"
COLLECTIONS = ("sentinel-2-c1-l2a", "sentinel-2-l2a")
REGIONS = {
    "kyushu": {"kyushu": [129.55, 30.9, 132.1, 34.0], "yakushima": [130.35, 30.2, 130.7, 30.5]},
    "japan": {"kyushu": [129.55, 30.9, 132.1, 34.0], "yakushima_tanega": [130.3, 30.2, 131.1, 30.9],
              "tsushima": [129.15, 34.05, 129.5, 34.75], "shikoku_chugoku": [130.8, 32.7, 134.8, 35.7],
              "kinki_kii": [134.2, 33.4, 136.9, 35.8], "chubu_kanto": [136.5, 34.5, 140.9, 37.0],
              "izu": [138.7, 32.4, 140.0, 35.0], "tohoku": [139.4, 37.0, 142.1, 41.6], "sado": [138.15, 37.75, 138.6, 38.35],
              "hokkaido": [139.3, 41.3, 145.9, 45.6], "ryukyu": [126.9, 26.0, 130.1, 28.6],
              "ogasawara": [142.05, 26.5, 142.3, 27.8]}}
PERIOD = ("2018-01-01T00:00:00Z", "2025-12-31T23:59:59Z")
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


# ------------------------------------------------------------------ inventory
def mgrs(item):
    p = item["properties"]
    if "grid:code" in p:
        return p["grid:code"].replace("MGRS-", "")
    if "s2:mgrs_tile" in p:
        return p["s2:mgrs_tile"]
    return f'{p["mgrs:utm_zone"]}{p["mgrs:latitude_band"]}{p["mgrs:grid_square"]}'


def search(collection, bbox):
    body = dict(collections=[collection], bbox=bbox, datetime="/".join(PERIOD), limit=200)
    rows, url, n = [], STAC, 0
    while True:
        for attempt in range(5):
            try:
                r = requests.post(url, json=body, timeout=(15, 120)); r.raise_for_status(); break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        page = r.json(); n += 1
        for it in page.get("features", []):
            a = it.get("assets", {})
            scl = a.get("scl") or a.get("SCL")
            if not scl:
                continue
            p = it["properties"]
            rows.append(dict(id=it["id"], tile=mgrs(it), datetime=p["datetime"], scl=scl["href"],
                             cloud_cover=p.get("eo:cloud_cover"), baseline=p.get("s2:processing_baseline"),
                             updated=p.get("updated"), collection=collection))
        nxt = [l for l in page.get("links", []) if l.get("rel") == "next"]
        if not nxt:
            return rows, n
        url = nxt[0]["href"]; body = nxt[0].get("body", body)


def inventory(out, region="kyushu"):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    rep = dict(region=region)
    for coll in COLLECTIONS:
        rows = []
        for name, bb in REGIONS[region].items():
            r, pages = search(coll, bb); rows += r; rep[f"{coll}:{name}:pages"] = pages
        rep[f"{coll}:items"] = len(rows)
        if rows:
            break
    d = pd.DataFrame(rows).drop_duplicates("id")
    d["t"] = pd.to_datetime(d["datetime"], utc=True, format="ISO8601")
    d["key"] = d["tile"] + "_" + d["t"].dt.strftime("%Y%m%dT%H%M%S")
    d = d.sort_values(["key", "baseline", "updated"]).drop_duplicates("key", keep="last")
    d.drop(columns=["key"]).to_csv(out / "scenes.csv", index=False)
    per = d.groupby("tile").agg(scenes=("id", "size"), first=("t", "min"), last=("t", "max"),
                                median_cloud=("cloud_cover", "median"))
    per.to_csv(out / "tiles.csv")
    rep.update(collection=coll, scenes=len(d), tiles=len(per),
               per_year=d["t"].dt.year.value_counts().sort_index().to_dict(),
               scenes_per_tile=per["scenes"].describe().round(1).to_dict())
    (out / "summary.json").write_text(json.dumps(rep, indent=2, default=str))
    (out / "matrix.json").write_text(json.dumps(sorted(per.index.tolist())))
    print(json.dumps(rep, default=str))


# ------------------------------------------------------------------ Stewartia records (GBIF, public)
TAXA = {5528315: "pseudocamellia", 5528333: "monadelpha", 5528305: "serrata"}
BAD_ISSUES = {"ZERO_COORDINATE", "COUNTRY_COORDINATE_MISMATCH", "COORDINATE_INVALID", "COORDINATE_OUT_OF_RANGE"}


def gbif(out):
    """Japanese wild-candidate records of the three Stewartia species (same filter as stewartia_gbif_all.py)."""
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in TAXA:
        off = 0
        while True:
            for attempt in range(5):
                try:
                    r = requests.get("https://api.gbif.org/v1/occurrence/search",
                                     params=dict(taxon_key=k, country="JP", limit=300, offset=off), timeout=(15, 90))
                    r.raise_for_status(); break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(5 * (attempt + 1))
            d = r.json(); rows += d["results"]; off += 300
            if d.get("endOfRecords") or off >= d["count"]:
                break
    keep = []
    for x in rows:
        if x.get("decimalLatitude") is None or x.get("speciesKey") not in TAXA:
            continue
        ok = (x.get("occurrenceStatus") in {"PRESENT", "DETECTED"} and x["basisOfRecord"] not in {"LIVING_SPECIMEN", "FOSSIL_SPECIMEN"}
              and not BAD_ISSUES.intersection(x.get("issues", []))
              and (x.get("establishmentMeans") or "").upper() not in {"MANAGED", "INTRODUCED", "INVASIVE", "NATURALISED", "CULTIVATED"})
        if ok:
            keep.append(dict(key=x["key"], species=TAXA[x["speciesKey"]], lat=x["decimalLatitude"], lon=x["decimalLongitude"],
                             unc=x.get("coordinateUncertaintyInMeters"), basis=x["basisOfRecord"], year=x.get("year"),
                             dataset=x.get("datasetKey"), event=x.get("eventID")))
    d = pd.DataFrame(keep).drop_duplicates("key")
    d.to_csv(out / "points.csv", index=False)
    rep = dict(fetched=len(rows), kept=len(d), by_species=d.species.value_counts().to_dict(),
               unc_le_1km=d[(d.unc > 0) & (d.unc <= 1000)].species.value_counts().to_dict(),
               unc_le_5km=d[(d.unc > 0) & (d.unc <= 5000)].species.value_counts().to_dict())
    (out / "points_summary.json").write_text(json.dumps(rep, indent=2)); print(json.dumps(rep))


def extract_points(points, f20, f60, z, cell, t60, prof, tile, out):
    """Per-record S2 cloud metrics: raw value, ERA5-cell mean, elevation residual within the cell,
    and percentile among elevation-matched (+-100 m) land pixels of the same cell, at 60 m and 1 km smoothing."""
    from pyproj import Transformer
    from scipy import ndimage
    import rasterio as rio
    P = pd.read_csv(points)
    x, y = Transformer.from_crs("EPSG:4326", prof["crs"], always_xy=True).transform(P.lon.values, P.lat.values)
    H, W = f60.shape
    col = (x - t60.c) / t60.a; row = (y - t60.f) / t60.e
    edge = np.minimum.reduce([col, row, W - col, H - row]) * abs(t60.a)
    inside = edge >= 1500
    if not inside.any():
        return 0
    good = np.isfinite(f60) & np.isfinite(z) & (z > -50)
    # 1 km disk mean of the 60 m field
    r = int(round(1000 / abs(t60.a))); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; k = ((yy ** 2 + xx ** 2) <= r * r).astype(np.float32)
    num = ndimage.convolve(np.where(good, f60, 0).astype(np.float32), k, mode="constant")
    den = ndimage.convolve(good.astype(np.float32), k, mode="constant")
    f1k = np.where(den > .5 * k.sum(), num / np.maximum(den, 1), np.nan)
    res = []
    cells = {}
    for i in np.flatnonzero(inside):
        c, rr = int(np.floor(col[i])), int(np.floor(row[i]))
        if not (0 <= c < W and 0 <= rr < H):
            continue
        cid = cell[rr, c]
        if cid not in cells:
            m = good & (cell == cid)
            zz, ff, gg = z[m], f60[m], f1k[m]
            beta = None
            if m.sum() >= 300 and zz.std() >= 20:
                X = np.column_stack([np.ones(m.sum()), zz, zz ** 2]); beta, *_ = np.linalg.lstsq(X, ff, rcond=None)
            cells[cid] = (zz, ff, gg, beta, float(np.nanmean(ff)) if m.any() else np.nan)
        zz, ff, gg, beta, cm = cells[cid]
        zp, fp, gp = float(z[rr, c]), float(f60[rr, c]), float(f1k[rr, c])
        band = np.abs(zz - zp) <= 100
        pct = float((ff[band] < fp).mean() + .5 * (ff[band] == fp).mean()) if band.sum() >= 50 and np.isfinite(fp) else np.nan
        g_ok = band & np.isfinite(gg)
        pct1k = float((gg[g_ok] < gp).mean() + .5 * (gg[g_ok] == gp).mean()) if g_ok.sum() >= 50 and np.isfinite(gp) else np.nan
        resid = fp - (beta[0] + beta[1] * zp + beta[2] * zp ** 2) if beta is not None and np.isfinite(zp) else np.nan
        cc, rr20 = int(np.floor((x[i] - prof["transform"].c) / prof["transform"].a)), int(np.floor((y[i] - prof["transform"].f) / prof["transform"].e))
        f20v = float(f20[rr20, cc]) if 0 <= rr20 < f20.shape[0] and 0 <= cc < f20.shape[1] else np.nan
        res.append(dict(key=int(P.key.iloc[i]), tile=tile, edge_m=float(edge[i]), z60=zp, f20=f20v, f60=fp, f1k=gp, cell=int(cid),
                        cell_mean=cm, resid60=resid, pct60=pct, pct1k=pct1k, band_n=int(band.sum())))
    pd.DataFrame(res).to_csv(out / f"{tile}_points.csv", index=False)
    return len(res)


# ------------------------------------------------------------------ accumulation
class Counts:
    """uint16 counts on the 20 m tile grid: by month and by year parity."""

    def __init__(self, shape):
        self.valid = np.zeros((12,) + shape, np.uint16)
        self.cloud = np.zeros((12,) + shape, np.uint16)
        self.valid_par = np.zeros((2,) + shape, np.uint16)
        self.cloud_par = np.zeros((2,) + shape, np.uint16)
        self.cirrus = np.zeros(shape, np.uint16)
        self.snow = np.zeros(shape, np.uint16)
        self.lock = threading.Lock()

    def add(self, scl, month, year):
        v = (scl >= 2) & (scl <= 11)
        c = (scl == 8) | (scl == 9)
        with self.lock:
            self.valid[month - 1] += v; self.cloud[month - 1] += c
            self.valid_par[year % 2] += v; self.cloud_par[year % 2] += c
            self.cirrus += scl == 10; self.snow += scl == 11


def read_scl(href):
    import rasterio as rio
    for attempt in range(4):
        try:
            with rio.open(href) as f:
                return f.read(1), f.profile
        except Exception:
            if attempt == 3:
                raise
            time.sleep(4 * (attempt + 1))


def accumulate(inv, tile, out, workers=8, points=None):
    import rasterio as rio
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(inv); d = d[d.tile == tile].copy(); d["t"] = pd.to_datetime(d["datetime"], utc=True, format="ISO8601")
    first, prof = read_scl(d.scl.iloc[0])
    shape = first.shape; acc = Counts(shape)
    ledger = []; start = time.perf_counter()

    def one(row):
        a = time.perf_counter()
        scl, p = read_scl(row.scl)
        if scl.shape != shape or p["transform"] != prof["transform"]:
            raise ValueError("grid mismatch")
        acc.add(scl, row.t.month, row.t.year)
        return dict(id=row.id, t=row.t.isoformat(), valid=float(((scl >= 2) & (scl <= 11)).mean()),
                    cloud=float(((scl == 8) | (scl == 9)).sum() / max(1, ((scl >= 2) & (scl <= 11)).sum())),
                    seconds=time.perf_counter() - a)

    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(one, r): r for r in d.itertuples()}
        for i, f in enumerate(as_completed(futs)):
            r = futs[f]
            try:
                ledger.append(dict(status="ok", **f.result()))
            except Exception as e:
                ledger.append(dict(status="failed", id=r.id, t=r.t.isoformat(), error=repr(e)[:300]))
            if i % 100 == 0:
                print(json.dumps(dict(done=i, of=len(futs), elapsed=round(time.perf_counter() - start))), flush=True)
    led = pd.DataFrame(ledger); led.to_csv(out / f"{tile}_ledger.csv", index=False)
    ok = int((led.status == "ok").sum())
    if ok < 0.9 * len(led):
        raise RuntimeError(f"{tile}: only {ok}/{len(led)} scenes read")
    write(acc, prof, tile, out)
    stats = analyse(acc, prof, tile, out, points)
    stats.update(tile=tile, scenes=len(led), scenes_ok=ok, elapsed_s=time.perf_counter() - start)
    (out / f"{tile}_stats.json").write_text(json.dumps(stats, indent=2, default=float))
    print("S2_STATS " + json.dumps(stats, default=float))


def freq(c, v):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(v > 0, c / np.maximum(v, 1), np.nan).astype(np.float32)


def write(acc, prof, tile, out):
    import rasterio as rio
    from rasterio.shutil import copy as rio_copy
    bands = {"cloud_annual": freq(acc.cloud.sum(0, dtype=np.uint32), acc.valid.sum(0, dtype=np.uint32))}
    for s, ms in SEASONS.items():
        i = [m - 1 for m in ms]
        bands[f"cloud_{s}"] = freq(acc.cloud[i].sum(0, dtype=np.uint32), acc.valid[i].sum(0, dtype=np.uint32))
    nv = acc.valid.sum(0, dtype=np.uint32)
    bands["cirrus_annual"] = freq(acc.cirrus, nv); bands["snow_annual"] = freq(acc.snow, nv)
    p = dict(driver="GTiff", width=prof["width"], height=prof["height"], count=len(bands) + 1, dtype="uint16",
             crs=prof["crs"], transform=prof["transform"], nodata=65535, tiled=True, blockxsize=512, blockysize=512,
             compress="deflate", predictor=2)
    tmp = out / f"{tile}.tmp.tif"
    with rio.open(tmp, "w", **p) as f:
        for k, (name, a) in enumerate(bands.items(), 1):
            f.write(np.where(np.isfinite(a), np.round(a * 10000), 65535).astype(np.uint16), k)
            f.set_band_description(k, name)
        f.write(np.minimum(nv, 65534).astype(np.uint16), len(bands) + 1); f.set_band_description(len(bands) + 1, "n_valid")
        f.update_tags(scale="0.0001 for fraction bands", source="Sentinel-2 L2A SCL via Earth Search (AWS)",
                      period="2018-2025", definition="cloud = SCL 8|9 over SCL 2..11 observations; no scene filter")
    rio_copy(tmp, out / f"{tile}_s2cloud_20m.tif", driver="COG", compress="DEFLATE", predictor=2,
             overview_resampling="AVERAGE"); tmp.unlink()


# ------------------------------------------------------------------ diagnostics on a 60 m grid
def glo90(w, s):
    n = f"Copernicus_DSM_COG_30_{'N' if s >= 0 else 'S'}{abs(s):02d}_00_{'E' if w >= 0 else 'W'}{abs(w):03d}_00_DEM"
    return f"https://copernicus-dem-90m.s3.amazonaws.com/{n}/{n}.tif"


def dem_on_grid(crs, transform, shape):
    """Copernicus GLO-90 DSM warped onto the given grid (NaN outside)."""
    import rasterio as rio
    from rasterio.warp import reproject, Resampling, transform_bounds
    h, w = shape
    west, south, east, north = transform_bounds(crs, "EPSG:4326", *rio.transform.array_bounds(h, w, transform))
    z = np.full(shape, np.nan, np.float32)
    for lo in range(int(np.floor(west)), int(np.floor(east)) + 1):
        for la in range(int(np.floor(south)), int(np.floor(north)) + 1):
            u = glo90(lo, la)
            try:
                with rio.open(u) as f:
                    tmp = np.full(shape, np.nan, np.float32)
                    reproject(rio.band(f, 1), tmp, dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
                              resampling=Resampling.bilinear)
            except Exception:
                continue
            z = np.where(np.isfinite(tmp) & ~np.isfinite(z), tmp, z)
    return np.where((z > -100) & (z < 9000), z, np.nan)


def block(a, b=3):
    h, w = a.shape[-2] // b * b, a.shape[-1] // b * b
    a = a[..., :h, :w]
    return a.reshape(a.shape[:-2] + (h // b, b, w // b, b)).sum(axis=(-3, -1), dtype=np.uint32)


def analyse(acc, prof, tile, out, points=None):
    """Is there fine-scale cloud structure beyond elevation, and does it repeat between year halves?"""
    from affine import Affine
    from pyproj import Transformer
    tr = prof["transform"]; t60 = Affine(tr.a * 3, tr.b, tr.c, tr.d, tr.e * 3, tr.f)
    nv = block(acc.valid.sum(0, dtype=np.uint32)); nc = block(acc.cloud.sum(0, dtype=np.uint32))
    vp = block(acc.valid_par); cp = block(acc.cloud_par)
    sn = block(acc.snow)
    f = freq(nc, nv); fe = freq(cp[0], vp[0]); fo = freq(cp[1], vp[1])
    z = dem_on_grid(prof["crs"], t60, f.shape)
    H, W = f.shape
    cols, rows = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
    x = t60.c + cols * t60.a; y = t60.f + rows * t60.e
    lon, lat = Transformer.from_crs(prof["crs"], "EPSG:4326", always_xy=True).transform(x, y)
    cell = (np.floor((lat + 90) * 4).astype(np.int64) * 1440 + np.floor(np.mod(lon, 360) * 4).astype(np.int64))
    snow_share = freq(sn, nv)
    if points:
        f60 = np.where((nv >= 150) & (snow_share < .05), f, np.nan)
        f20 = freq(acc.cloud.sum(0, dtype=np.uint32), acc.valid.sum(0, dtype=np.uint32))
        n_pts = extract_points(points, f20, f60, z, cell, t60, prof, tile, out)
    ok = np.isfinite(f) & np.isfinite(fe) & np.isfinite(fo) & np.isfinite(z) & (z >= 200) & (nv >= 150) & \
         (vp[0] >= 60) & (vp[1] >= 60) & (snow_share < .05)
    res = dict(pixels_60m_land_ge200=int(ok.sum()), n_valid_median=float(np.median(nv[ok])) if ok.any() else None,
               points=n_pts if points else None)
    if ok.sum() < 2000:
        return res
    d = pd.DataFrame(dict(f=f[ok], fe=fe[ok], fo=fo[ok], z=z[ok], cell=cell[ok], cnt=nv[ok], cnt_e=vp[0][ok], cnt_o=vp[1][ok],
                          lat=lat[ok], lon=lon[ok]))
    res["rho_cloud_elevation"] = float(d[["f", "z"]].corr("spearman").iloc[0, 1])
    # within ERA5 0.25 deg cells: remove a quadratic in elevation, fitted per cell (cells with >= 300 px)
    parts = []
    for c, g in d.groupby("cell"):
        if len(g) < 300 or g.z.std() < 20:
            continue
        X = np.column_stack([np.ones(len(g)), g.z, g.z ** 2])
        out_ = {}
        for k in ("f", "fe", "fo"):
            beta, *_ = np.linalg.lstsq(X, g[k].values, rcond=None)
            out_[k] = g[k].values - X @ beta
        parts.append(pd.DataFrame(dict(cell=c, rf=out_["f"], re=out_["fe"], ro=out_["fo"], f=g.f.values, z=g.z.values,
                                       cnt=g["cnt"].values, cnt_e=g["cnt_e"].values, cnt_o=g["cnt_o"].values)))
    if not parts:
        return res
    r = pd.concat(parts)
    tot = d[d.cell.isin(r.cell.unique())]
    within_var = tot.groupby("cell").f.var().mean()
    res.update(cells=int(r.cell.nunique()), pixels_in_cells=int(len(r)),
               within_cell_sd=float(np.sqrt(within_var)),
               within_cell_resid_sd_after_elevation=float(r.rf.std()),
               elevation_r2_within_cell=float(1 - r.rf.var() / within_var),
               # binomial noise of the full-period frequency, for scale
               noise_sd_full=float(np.sqrt(np.mean(r.f * (1 - r.f) / r["cnt"]))),
               # split-half: do elevation-removed residuals from even and odd years agree?
               split_half_resid_r=float(np.corrcoef(r.re, r.ro)[0, 1]),
               noise_sd_half=float(np.sqrt(np.mean(r.f * (1 - r.f) / np.minimum(r["cnt_e"], r["cnt_o"])))))
    sh = res["split_half_resid_r"]
    res["resid_reliability_spearman_brown"] = float(2 * sh / (1 + sh)) if sh > -1 else None
    res["resid_signal_sd"] = float(np.sqrt(max(r.rf.var() * res["resid_reliability_spearman_brown"], 0)))
    quicklook(f, z, tile, out)
    return res


def quicklook(f, z, tile, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gy, gx = np.gradient(np.nan_to_num(z), 60.0)
    shade = np.clip(.6 + .4 * (-gx - gy) / (np.hypot(gx, gy) + 1e-6) * np.minimum(np.hypot(gx, gy), 1), 0, 1)
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.6))
    ax[0].imshow(shade, cmap="gray"); ax[0].contour(z, levels=[300, 600, 900, 1200, 1500], colors="k", linewidths=.25)
    im = ax[0].imshow(np.where(np.nan_to_num(z) >= 1, f, np.nan), cmap="Blues", vmin=np.nanquantile(f, .02),
                      vmax=np.nanquantile(f, .98), alpha=.85)
    fig.colorbar(im, ax=ax[0], fraction=.046, label="cloud frequency 2018-2025 (S2 SCL, ~10:30 local)")
    ax[0].set_title(f"{tile} Sentinel-2 cloud frequency (60 m view)")
    ok = np.isfinite(f) & np.isfinite(z) & (z >= 1)
    s = np.flatnonzero(ok.ravel())[::23]
    ax[1].scatter(z.ravel()[s], f.ravel()[s], s=.5, alpha=.25); ax[1].set_xlabel("DSM m"); ax[1].set_ylabel("cloud frequency")
    ax[1].set_title("frequency vs elevation")
    for a in ax[:1]:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(out / f"{tile}_quicklook.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inventory"); a.add_argument("--out", required=True); a.add_argument("--region", default="kyushu")
    a = sub.add_parser("gbif"); a.add_argument("--out", required=True)
    a = sub.add_parser("validate"); a.add_argument("--points", required=True); a.add_argument("--tiles", required=True)
    a.add_argument("--out", required=True)
    a = sub.add_parser("accumulate"); a.add_argument("--inventory", required=True); a.add_argument("--tile", required=True)
    a.add_argument("--out", required=True); a.add_argument("--workers", type=int, default=8); a.add_argument("--points")
    x = ap.parse_args()
    if x.cmd == "inventory":
        inventory(x.out, x.region)
    elif x.cmd == "gbif":
        gbif(x.out)
    elif x.cmd == "validate":
        from scripts.s2_stewartia import validate
        validate(x.points, x.tiles, x.out)
    else:
        accumulate(x.inventory, x.tile, x.out, x.workers, x.points)
