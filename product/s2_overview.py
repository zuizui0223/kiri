"""Per-tile 100 m overview of the Sentinel-2 cloud frequency in EPSG:4326 (cloud_annual, n_valid)."""
import sys
from pathlib import Path
import numpy as np
import rasterio as rio
from rasterio.warp import calculate_default_transform, reproject, Resampling

src_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
with rio.open(src_path) as s:
    names = list(s.descriptions)
    cloud = s.read(names.index("cloud_annual") + 1).astype(np.float32)
    nval = s.read(names.index("n_valid") + 1).astype(np.float32)
    cloud[cloud == 65535] = np.nan
    nval[s.read_masks(1) == 0] = np.nan
    res = 0.001
    tr, w, h = calculate_default_transform(s.crs, "EPSG:4326", s.width, s.height, *s.bounds, resolution=res)
    for name, arr, scale in (("cloud", cloud, 1e-4), ("nvalid", nval, 1.0)):
        dst = np.full((h, w), np.nan, np.float32)
        reproject(arr, dst, src_transform=s.transform, src_crs=s.crs, dst_transform=tr, dst_crs="EPSG:4326",
                  resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
        out = np.where(np.isfinite(dst), np.round(dst * scale * (10000 if name == "cloud" else 1)), 65535).astype(np.uint16)
        with rio.open(out_dir / f"{src_path.stem}_{name}_100m.tif", "w", driver="GTiff", width=w, height=h, count=1,
                      dtype="uint16", crs="EPSG:4326", transform=tr, nodata=65535, compress="deflate", tiled=True) as d:
            d.write(out, 1)
print("overview", src_path.name, w, h)
