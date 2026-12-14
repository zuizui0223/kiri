"""KIRI-MCI v1 pilot: column windows from real DEM tiles, ERA5 accumulation, 3 arcsec rendering.

  python -m scripts.mci_pilot columns --tiles config/mci_pilot_tiles.json --out results/columns
  python -m scripts.mci_pilot accumulate --columns results/columns/columns.npz --month 6 --years 2011 2020 --budget-min 50 --out results/acc
  python -m scripts.mci_pilot render --acc results/acc --tile -17 28 --out results/tiles
"""
import argparse
import json
import pathlib
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from kiri import mci
from kiri.grid import tile_spec

BAND_SCALE_NOTE = "float32 raw mean cloud-fraction proxy, not calibrated local time frequency; NaN = unresolved or not land"


# ------------------------------------------------------------------ terrain helpers
def dem_tile(w, s):
    """Copernicus GLO-90 DSM on the 3 arcsec pixel-area grid of tile (w, s); None if no source tile."""
    import rasterio as rio
    import requests
    from affine import Affine
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import Resampling
    from scripts.global_tile_pilot import urls
    spec = tile_spec(w, s, 3); n = spec["width"]
    url = urls(w, s)[0]
    r = requests.get(url, timeout=(15, 120))
    if r.status_code in (403, 404):
        return None
    r.raise_for_status()
    with tempfile.TemporaryDirectory() as t:
        p = pathlib.Path(t) / "dem.tif"; p.write_bytes(r.content)
        with rio.open(p) as f, WarpedVRT(f, crs="EPSG:4326", transform=Affine(*spec["transform"]), width=n, height=n,
                                         dtype="float32", nodata=np.nan, resampling=Resampling.bilinear) as v:
            z = v.read(1)
    return np.where((z > -500) & (z < 9000), z, np.nan)


def pixel_coords(w, s, n=1200):
    c = (np.arange(n) + .5) / n
    lon = w + c
    lat = s + 1 - c
    return np.meshgrid(lon, lat)


# ------------------------------------------------------------------ columns
def columns(tiles_path, out):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    tiles = json.loads(pathlib.Path(tiles_path).read_text())["tiles"]
    frames = []; ledger = []
    for t in tiles:
        w, s = int(t["west"]), int(t["south"])
        z = dem_tile(w, s)
        if z is None:
            ledger.append(dict(tile=t["name"], status="no_dem")); continue
        lon, lat = pixel_coords(w, s)
        ok = np.isfinite(z)
        ids, _ = mci.bilinear_corners(lon[ok], lat[ok])
        zz = z[ok]
        for k in range(4):
            frames.append(pd.DataFrame({"id": ids[k], "z": zz}).groupby("id").z.agg(["min", "max"]))
        ledger.append(dict(tile=t["name"], status="ok", dem_pixels=int(ok.sum()), zmax=float(np.nanmax(z))))
    d = pd.concat(frames).groupby(level=0).agg({"min": "min", "max": "max"})
    cols = mci.Columns.from_minmax(d.index.values, d["min"].values, d["max"].values)
    np.savez_compressed(out / "columns.npz", ids=cols.ids, lo=cols.lo, hi=cols.hi)
    rep = dict(status="pilot_columns", columns=len(cols), entries=int(cols.offset[-1]), tiles=ledger)
    (out / "summary.json").write_text(json.dumps(rep, indent=2)); print(json.dumps(rep))


def load_columns(path):
    f = np.load(path)
    return mci.Columns(f["ids"], f["lo"], f["hi"])


# ------------------------------------------------------------------ accumulation
def ordered_slots(years, month):
    """Prefix-balanced order: whole sample days, cycling years, all 8 hours per day."""
    s = mci.slots(years, [month])
    k = np.array([mci.sample_days(t.year, t.month).index(t.day) for t in s])
    return s[np.lexsort((s.hour, s.year, k))]


def accumulate(columns_path, month, years, budget_min, out, allow_partial=False):
    from scripts.mci_era5 import Source
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    cols = load_columns(columns_path); acc = mci.Accumulator(cols)
    src = Source(); plan = ordered_slots(range(years[0], years[1] + 1), month)
    ledger = []; start = time.perf_counter(); budget = budget_min * 60
    pre = ThreadPoolExecutor(1)

    def get(t):
        for attempt in range(3):
            try:
                return src.fetch(t, cols.ids)
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))

    nxt = pre.submit(get, plan[0]) if len(plan) else None
    for i, t in enumerate(plan):
        a = time.perf_counter(); rec = dict(slot=t.isoformat())
        try:
            h, c, p = nxt.result()
            nxt = pre.submit(get, plan[i + 1]) if i + 1 < len(plan) and time.perf_counter() - start < budget else None
            missing = int(acc.n_missing.sum()); acc.add(t, h, c, p)
            rec.update(status="ok", invalid_columns=int(acc.n_missing.sum()) - missing)
        except Exception as e:
            rec.update(status="failed", error=repr(e), tb=traceback.format_exc()[-800:])
            nxt = pre.submit(get, plan[i + 1]) if i + 1 < len(plan) and time.perf_counter() - start < budget else None
        rec["seconds"] = time.perf_counter() - a; ledger.append(rec)
        if i % 8 == 0:
            print(json.dumps({k: v for k, v in rec.items() if k != "tb"}), flush=True)
        if nxt is None:
            break
    ok = sum(r["status"] == "ok" for r in ledger)
    complete = bool(ok == len(plan) and len(plan) > 0 and np.all(acc.n_all.sum(0) == len(plan))
                    and not acc.n_missing.any())
    rep = dict(status="pilot_accumulation", month=month, years=list(years), planned=len(plan), attempted=len(ledger),
               successful=ok, complete=complete, partial_allowed=bool(allow_partial),
               minimum_column_coverage=float(acc.n_all.sum(0).min() / len(plan)) if len(plan) else 0.,
               elapsed_s=time.perf_counter() - start,
               mean_s_per_slot=float(np.mean([r["seconds"] for r in ledger])) if ledger else None,
               hours_day=int(acc.n_all[0].max()), hours_night=int(acc.n_all[1].max()),
               years_covered=sorted({pd.Timestamp(r["slot"]).year for r in ledger if r["status"] == "ok"}))
    (out / f"summary_{month:02d}.json").write_text(json.dumps(rep, indent=2))
    (out / f"ledger_{month:02d}.json").write_text(json.dumps(ledger))
    acc.save(out / f"month_{month:02d}.npz", month=month, years=list(years), planned=len(plan),
             attempted=len(ledger), successful=ok, complete=complete, partial_allowed=bool(allow_partial))
    print(json.dumps(rep))
    if ok == 0 or (not complete and not allow_partial):
        raise RuntimeError("incomplete accumulation; inspect summary/ledger or explicitly use --allow-partial for a pilot")
    return rep


# ------------------------------------------------------------------ rendering
def kapos_inputs(z, lat_c):
    """Slope (deg) and 7 km local range at 30 arcsec blocks, broadcast back to 3 arcsec.
    Tile-only: within 7 km of the tile edge the range is truncated (flagged in metadata)."""
    from scipy import ndimage
    n = z.shape[0]; b = 10; m = n // b
    zb = z[:m * b, :m * b].reshape(m, b, m, b)
    mean = np.nanmean(zb, axis=(1, 3)); zmax = np.nanmax(zb, axis=(1, 3)); zmin = np.nanmin(zb, axis=(1, 3))
    dy = 30 / 3600 * 111_320.0; dx = dy * np.cos(np.deg2rad(lat_c))
    filled = np.where(np.isfinite(mean), mean, np.nanmean(mean))
    gy, gx = np.gradient(filled, dy, dx)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = (np.degrees(np.arctan2(-gx, gy)) + 360) % 360       # direction the slope faces, 0 = north
    ry, rx = 7000 / dy, 7000 / dx
    yy, xx = np.mgrid[-int(ry):int(ry) + 1, -int(rx):int(rx) + 1]
    fp = (yy / ry) ** 2 + (xx / rx) ** 2 <= 1
    hi = ndimage.maximum_filter(np.where(np.isfinite(zmax), zmax, -1e9), footprint=fp, mode="nearest")
    lo = ndimage.minimum_filter(np.where(np.isfinite(zmin), zmin, 1e9), footprint=fp, mode="nearest")
    rng = hi - lo
    up = lambda a: np.kron(a, np.ones((b, b)))[:n, :n]
    return up(slope), up(rng), up(aspect)


def load_climatology(acc_dir, allow_partial=False):
    """Load complete monthly artifacts; old files are checked from their year metadata.

    Successful workflow status alone is not a completeness criterion. The stored
    column counts must cover the intended schedule, including valid precipitation.
    """
    accs = {}; coverage = []; reference_years = None
    for m in range(1, 13):
        p = pathlib.Path(acc_dir) / f"month_{m:02d}.npz"
        a = mci.Accumulator.load(p)
        meta = a.meta
        summary = pathlib.Path(acc_dir) / f"summary_{m:02d}.json"
        if summary.exists():
            # Legacy artifacts have no explicit complete flag; their counts
            # and saved period still permit independent completeness checks.
            meta = {**json.loads(summary.read_text()), **meta}
        if meta.get("month", m) != m:
            raise ValueError(f"artifact month differs from filename: {p.name}")
        years = meta.get("years")
        valid_years = (isinstance(years, (list, tuple)) and len(years) == 2
                       and all(isinstance(y, int) for y in years) and 1 <= years[0] <= years[1] <= 9999)
        if valid_years:
            years = tuple(years)
            if reference_years is not None and years != reference_years:
                raise ValueError("monthly artifacts use different year periods")
            reference_years = years
        expected = len(mci.slots(range(years[0], years[1] + 1), [m])) if valid_years else 0
        complete = bool(expected > 0 and np.all(a.n_all.sum(0) == expected) and not a.n_missing.any())
        for field in ("planned", "attempted", "successful"):
            if field in meta and meta[field] != expected:
                complete = False
        if meta.get("complete") is False:
            complete = False
        coverage.append(dict(month=m, planned=expected, complete=complete,
                             minimum_valid_hours=int(a.n_all.sum(0).min())))
        if not complete and not allow_partial:
            raise ValueError(f"incomplete or unverified month {m:02d}; --allow-partial is required for a partial pilot")
        accs[m] = a
    clim = mci.Climatology.from_months(accs)
    clim.coverage_complete = all(row["complete"] for row in coverage)
    clim.coverage = coverage
    clim.year_bounds = reference_years
    return clim


def point_layers(clim, lon, lat, z):
    """Raw predictor layers with explicit monthly diel and dry-joint denominators."""
    h_all = clim.query(lon, lat, z, "all"); h_dry = clim.query(lon, lat, z, "dry")
    diel = clim.query(lon, lat, z, "diel"); below = clim.query(lon, lat, z, "below")
    annual_diel = mci.annual_diel(diel, clim.query_diel_share(lon, lat))
    layers = {"cif_annual": mci.annual(h_all)}
    for month in range(12):
        layers[f"cif_{month + 1:02d}"] = h_all[month]
        layers[f"cif_day_{month + 1:02d}"] = diel[month, 0]
        layers[f"cif_night_{month + 1:02d}"] = diel[month, 1]
    layers.update(cif_day=annual_diel[0], cif_night=annual_diel[1], cif_dry=mci.annual(h_dry),
                  below_lowest_level_share=mci.annual(below))
    # Compatibility alias for existing pilot summaries; not model-ground height.
    layers["below_model_share"] = layers["below_lowest_level_share"]
    return layers


def render(acc_dir, w, s, out, allow_partial=False):
    import rasterio as rio
    from affine import Affine
    from rasterio.shutil import copy as rio_copy
    from scripts.global_tile_pilot import terrain
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    clim = load_climatology(acc_dir, allow_partial=allow_partial)
    spec = tile_spec(w, s, 3); n = spec["width"]
    z, lc, land, valid, meta = terrain(w, s, spec)
    lon, lat = pixel_coords(w, s, n)
    P = valid
    zq, xq, yq = z[P].astype(float), lon[P], lat[P]
    slope, rng, aspect = kapos_inputs(z, s + .5)
    kap = mci.kapos_classes(z, slope, rng)
    layers = point_layers(clim, xq, yq, zq)
    bands = {}
    for k, v in layers.items():
        a = np.full((n, n), np.nan, np.float32); a[P] = v; bands[k] = a
    bands["kapos_class"] = np.where(valid, kap, 0).astype(np.float32)
    bands["dsm_m"] = np.where(valid, z, np.nan).astype(np.float32)
    dest = out / f"{spec['id']}_mci_v1_pilot.tif"
    with tempfile.TemporaryDirectory() as t:
        p = pathlib.Path(t) / "x.tif"
        with rio.open(p, "w", driver="GTiff", width=n, height=n, count=len(bands), dtype="float32", crs="EPSG:4326",
                      transform=Affine(*spec["transform"]), nodata=np.nan, tiled=True, blockxsize=256, blockysize=256,
                      compress="deflate", predictor=3) as f:
            for i, (k, v) in enumerate(bands.items(), 1):
                f.write(v, i); f.set_band_description(i, k)
            f.update_tags(product="KIRI-MCI v1 pilot", quantity="cloud fraction at DSM surface height, ERA5 model levels 88-137",
                          note=BAND_SCALE_NOTE, terrain="Copernicus GLO-90 DSM; ESA WorldCover 2021 land mask",
                          attribution="Contains modified Copernicus DEM GLO-90, ESA WorldCover 2021 and Copernicus Climate Change Service ERA5 information",
                          kapos="Kapos et al. 2000 K1-K6, 30 arcsec slope/7 km range, tile-only range near edges",
                          calibration="none (raw cloud-fraction proxy, pilot)",
                          dry_quantity="mean CF times I(precipitation < 0.1 mm/h), divided by all supported hours",
                          below_quantity="target at/below lowest atmospheric full level; not actual model-ground orography",
                          annual_diel_weights="month days times sampled day/night share at ERA5 column centres",
                          coverage="complete" if clim.coverage_complete else "partial pilot",
                          years=str(clim.year_bounds))
        rio_copy(p, dest, driver="COG", compress="DEFLATE", blocksize=256, overview_resampling="AVERAGE")
    rep = dict(tile=spec["id"], land_pixels=int(land.sum()), valid_pixels=int(P.sum()),
               resolved_share=float(np.isfinite(layers["cif_annual"]).mean()), bytes=dest.stat().st_size,
               coverage_complete=clim.coverage_complete, partial_allowed=bool(allow_partial),
               coverage_by_month=clim.coverage)
    rep.update(summarize(bands, aspect, valid))
    (out / f"{spec['id']}_summary.json").write_text(json.dumps(rep, indent=2, allow_nan=False, default=float))
    quicklook(bands, out / f"{spec['id']}_quicklook.png", spec["id"])
    print("MCI_SUMMARY " + json.dumps(rep, allow_nan=False, default=float))
    return rep


SECTORS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def summarize(b, aspect, valid):
    """CIF by 250 m elevation band and by 8 aspect sectors (direction the slope faces)."""
    z = b["dsm_m"]; f = b["cif_annual"]; ok = valid & np.isfinite(f)
    sector = (((aspect + 22.5) % 360) // 45).astype(int)
    rows = []
    for lo in range(0, 6000, 250):
        m = ok & (z >= lo) & (z < lo + 250)
        if m.sum() < 200:
            continue
        r = dict(z_lo=lo, pixels=int(m.sum()), cif_mean=float(np.mean(f[m])), cif_p90=float(np.quantile(f[m], .9)),
                 day=float(np.nanmean(b["cif_day"][m])), night=float(np.nanmean(b["cif_night"][m])),
                 dry=float(np.nanmean(b["cif_dry"][m])), below=float(np.nanmean(b["below_model_share"][m])),
                 jja=float(np.nanmean(np.mean([b[f"cif_{k:02d}"][m] for k in (6, 7, 8)], axis=0))),
                 djf=float(np.nanmean(np.mean([b[f"cif_{k:02d}"][m] for k in (12, 1, 2)], axis=0))))
        for i, name in enumerate(SECTORS):
            q = m & (sector == i)
            if q.sum() >= 100:
                r[name] = float(np.mean(f[q]))
        rows.append(r)
    out = dict(by_elevation=rows)
    if ok.any():
        mt = ok & (b["kapos_class"] > 0)
        out.update(cif_annual_mean=float(np.mean(f[ok])), cif_annual_max=float(np.max(f[ok])),
                   cif_mountain_mean=float(np.mean(f[mt])) if mt.any() else None,
                   mountain_share=float(mt.sum() / ok.sum()),
                   peak_band=max(rows, key=lambda r: r["cif_mean"])["z_lo"] if rows else None)
    return out


def quicklook(b, path, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = b["dsm_m"][::2, ::2]; f = b["cif_annual"][::2, ::2]
    gy, gx = np.gradient(np.nan_to_num(z), 185.0)
    shade = np.clip(.6 + .4 * (-gx - gy) / (np.hypot(gx, gy) + 1e-6) * np.minimum(np.hypot(gx, gy), 1), 0, 1)
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.6))
    ax[0].imshow(shade, cmap="gray"); ax[0].contour(z, levels=np.arange(250, 6000, 250), colors="k", linewidths=.2)
    im = ax[0].imshow(f, cmap="Blues", vmin=0, vmax=np.nanquantile(f, .99) if np.isfinite(f).any() else 1, alpha=.85)
    fig.colorbar(im, ax=ax[0], fraction=.046, label="annual mean model CF at terrain height (uncalibrated)")
    ax[0].set_title(f"{name} raw CF proxy")
    d = b["cif_night"][::2, ::2] - b["cif_day"][::2, ::2]
    v = np.nanquantile(np.abs(d), .98) if np.isfinite(d).any() else .1
    im = ax[1].imshow(d, cmap="RdBu_r", vmin=-v, vmax=v); fig.colorbar(im, ax=ax[1], fraction=.046, label="night - day")
    ax[1].set_title("night minus day")
    zz = b["dsm_m"].ravel(); ff = b["cif_annual"].ravel(); ok = np.isfinite(zz) & np.isfinite(ff)
    sel = np.flatnonzero(ok)[::37]
    ax[2].scatter(ff[sel], zz[sel], s=1, alpha=.3); ax[2].set_xlabel("raw annual CF proxy"); ax[2].set_ylabel("DSM m")
    ax[2].set_title("raw CF proxy vs elevation")
    for a in ax[:2]:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("columns"); a.add_argument("--tiles", required=True); a.add_argument("--out", required=True)
    a = sub.add_parser("accumulate"); a.add_argument("--columns", required=True); a.add_argument("--month", type=int, required=True)
    a.add_argument("--years", type=int, nargs=2, required=True); a.add_argument("--budget-min", type=float, default=50)
    a.add_argument("--out", required=True)
    a.add_argument("--allow-partial", action="store_true", help="explicitly allow and label incomplete pilot accumulation")
    a = sub.add_parser("render"); a.add_argument("--acc", required=True); a.add_argument("--tile", type=int, nargs=2, required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--allow-partial", action="store_true", help="explicitly allow and label incomplete pilot artifacts")
    x = ap.parse_args()
    if x.cmd == "columns":
        columns(x.tiles, x.out)
    elif x.cmd == "accumulate":
        accumulate(x.columns, x.month, x.years, x.budget_min, x.out, allow_partial=x.allow_partial)
    else:
        render(x.acc, x.tile[0], x.tile[1], x.out, allow_partial=x.allow_partial)
