"""Caution flags for the S2 cloud tiles. measure: distances at records; build: uint8 flag tile (docs/CAUTION_LAYER_PLAN.md)."""
import sys, glob
from pathlib import Path
import numpy as np, rasterio as rio
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.windows import from_bounds
from scipy import ndimage
U = "/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N{:02d}E{:03d}_Map.tif"


def surface(crs, tr, shape):
    """(bare, water) boolean grids: any 10 m WorldCover pixel of the class inside the 20 m pixel."""
    W, S, E, N = transform_bounds(crs, "EPSG:4326", *rio.transform.array_bounds(*shape, tr))
    bare, land = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8); water = np.zeros(shape, np.uint8)
    for la in range(int(S // 3 * 3), int(N) + 1, 3):
        for lo in range(int(W // 3 * 3), int(E) + 1, 3):
            try:
                f = rio.open(U.format(la, lo))
            except rio.errors.RasterioIOError as e:
                if "404" in str(e) or "does not exist" in str(e) or "not recognized" in str(e): continue   # all-sea tile
                raise
            with f:
                w = from_bounds(max(W, lo), max(S, la), min(E, lo + 3), min(N, la + 3), f.transform).round_offsets().round_lengths()
                if w.width < 2 or w.height < 2: continue
                a, t = f.read(1, window=w), f.window_transform(w)
            for cls, out in (((60,), bare), ((80,), water), ((10, 20, 30, 40, 50, 60, 70, 90, 95, 100), land)):
                d = np.zeros(shape, np.uint8)
                reproject(np.isin(a, cls).astype(np.uint8), d, src_transform=t, src_crs=f.crs, dst_transform=tr, dst_crs=crs, resampling=Resampling.max)
                np.maximum(out, d, out=out)
    return bare > 0, (water > 0) | (land == 0)


def dist(m, tr):
    return ndimage.distance_transform_edt(~m) * abs(tr.a) if m.any() else np.full(m.shape, 1e6)


def main():
    mode, path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    tile = Path(path).name.split("_")[0]
    with rio.open(path) as s:
        names, crs, tr, shape, prof = [n.lower() for n in s.descriptions], s.crs, s.transform, s.shape, s.profile
        nv = s.read(names.index("n_valid") + 1); snow = s.read(names.index("snow_annual") + 1); c = s.read(1)
    b, w = surface(crs, tr, shape); db, dw = dist(b, tr), dist(w, tr)
    if mode == "measure":
        import pandas as pd
        from pyproj import Transformer
        d = pd.read_csv("fog_rec/records.csv"); p = pd.concat([pd.read_csv(x) for x in glob.glob("fog_s2/**/s2_*.csv", recursive=True)])
        d = d.merge(p.sort_values("edge_m").drop_duplicates("uid", keep="last"), on="uid"); d = d[d.tile == tile]
        x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(d.lon.values, d.lat.values)
        r, k = (np.asarray(v).astype(int) for v in rio.transform.rowcol(tr, x, y))
        d.assign(db=db[r, k], dw=dw[r, k], fine=100 * (d.v60_jja - d.v1k_jja))[["name", "z60", "db", "dw", "fine"]].to_csv(out / f"{tile}.csv", index=False)
        print("measured", tile, len(d), "bare %.3f water %.3f" % (b.mean(), w.mean())); return
    DB, DW = float(sys.argv[4]), float(sys.argv[5])
    f = (db <= DB) * 1 + (dw <= DW) * 2 + ((snow >= 500) & (snow < 65535)) * 4 + (nv < 50) * 8
    f = np.where(c == 65535, 255, f).astype(np.uint8)
    with rio.open(out / f"kiri_s2cloud_v1_{tile}_caution_20m.tif", "w", driver="COG", width=shape[1], height=shape[0], count=1, dtype="uint8",
                  crs=crs, transform=tr, nodata=255, compress="deflate") as o:
        o.write(f, 1); o.set_band_description(1, "caution bits: 1 near bare, 2 near water, 4 snow>=5%, 8 n_valid<50")
        o.update_tags(bare_m=DB, water_m=DW, source="ESA WorldCover 2021 v200 (CC BY 4.0)")
    v = f[f < 255]; print("built", tile, {k: round(float((v & k > 0).mean()), 4) for k in (1, 2, 4, 8)} if len(v) else "empty")


main()
