"""Convert a frozen-render MCI pilot tile (float32, named bands) into the β1 layout.

  TILE_1991_2020_strict.tif  uint16, 39 bands, value×0.00002 = fraction, 65535 = not valid. Valid only where support = 1.
  TILE_1991_2020_all.tif     same, but also keeps support = 2 pixels (lowest-level substitution), for flagged use.
  TILE_1991_2020_support.tif uint8: 0 out of scope, 1 all 39 finite and no substitution, 2 finite with substitution, 3 unresolved.
Band order: 1 annual; 2–13 months; 14–15 annual day, night; 16–27 monthly day; 28–39 monthly night.
"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio as rio
from rasterio.shutil import copy as rio_copy

ORDER = (["cif_annual"] + [f"cif_{m:02d}" for m in range(1, 13)] + ["cif_day", "cif_night"]
         + [f"cif_day_{m:02d}" for m in range(1, 13)] + [f"cif_night_{m:02d}" for m in range(1, 13)])
SCALE = 0.00002


def convert(src: Path, out: Path) -> dict:
    tile = src.name.split("_")[0]
    with rio.open(src) as s:
        names = list(s.descriptions)
        stack = np.stack([s.read(names.index(k) + 1) for k in ORDER]).astype(np.float64)
        below = s.read(names.index("below_lowest_level_share") + 1)
        dsm = s.read(names.index("dsm_m") + 1)
        prof = dict(driver="GTiff", width=s.width, height=s.height, crs=s.crs, transform=s.transform,
                    tiled=True, blockxsize=256, blockysize=256, compress="deflate")
        tags = s.tags()
    scope = np.isfinite(dsm)
    finite = np.isfinite(stack).all(0)
    support = np.zeros(dsm.shape, np.uint8)
    support[scope & ~finite] = 3
    support[scope & finite & (below > 0)] = 2
    support[scope & finite & ~(below > 0)] = 1
    q = np.where(np.isfinite(stack), np.clip(np.round(stack / SCALE), 0, 65534), 65535).astype(np.uint16)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(product="kiri MCI v1.0.0-beta.1 (Japan render)", quantity="mean ERA5 cloud fraction at the DSM surface height",
                scale=str(SCALE), nodata="65535", period="1991-2020 sampled normal (11,520 slots)",
                frozen_code="0ece1c66894d3b4bd7800271482005c5df487b22", accumulation_run="49945854061",
                attribution=tags.get("attribution", ""))
    for kind, keep in (("strict", support == 1), ("all", (support == 1) | (support == 2))):
        tmp = out / f"{tile}_{kind}.tmp.tif"
        with rio.open(tmp, "w", count=39, dtype="uint16", nodata=65535, predictor=2, **prof) as f:
            for i, k in enumerate(ORDER, 1):
                f.write(np.where(keep, q[i - 1], 65535), i)
                f.set_band_description(i, k)
            f.update_tags(**meta, validity="support == 1" if kind == "strict" else "support in (1, 2); 2 = lowest-level substitution")
        rio_copy(tmp, out / f"{tile}_1991_2020_{kind}.tif", driver="COG", compress="DEFLATE", predictor=2,
                 overview_resampling="NEAREST")
        tmp.unlink()
    tmp = out / f"{tile}_support.tmp.tif"
    with rio.open(tmp, "w", count=1, dtype="uint8", nodata=None, **prof) as f:
        f.write(support, 1)
        f.set_band_description(1, "support: 0 out of scope, 1 valid, 2 lowest-level substitution, 3 unresolved")
    rio_copy(tmp, out / f"{tile}_1991_2020_support.tif", driver="COG", compress="DEFLATE", overview_resampling="NEAREST")
    tmp.unlink()
    rep = dict(tile=tile, scope=int(scope.sum()), **{f"support_{k}": int((support == k).sum()) for k in (1, 2, 3)})
    rep["strict_share"] = rep["support_1"] / max(rep["scope"], 1)
    ann = stack[0][support == 1]
    rep["annual_median_strict"] = float(np.median(ann)) if ann.size else None
    (out / f"{tile}_1991_2020.json").write_text(json.dumps(rep, indent=1))
    print("MCI_TILE " + json.dumps(rep), flush=True)
    return rep


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
