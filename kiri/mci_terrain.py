"""Small real-neighbour terrain windows; no artificial padding at tile edges."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter


def terrain_from_sources(load_source, lon, lat, sigma_m=500., pixels_per_degree=1200):
    """Mosaic native point-registered GeoTIFFs BEFORE resampling a small window.

    Separately warping one-degree Copernicus tiles leaves a nodata row/column at
    the east/south border. Such cached arrays cannot supply the missing edge
    samples. Native adjacent sources are first mosaicked on their registered
    grid (nearest resampling only if native longitudinal spacing differs), then
    bilinearly mapped to the common 3-arcsecond pixel-area window. No elevation
    values are filled across actual source nodata.
    """
    from contextlib import ExitStack
    import rasterio
    from affine import Affine
    from rasterio.merge import merge
    from rasterio.warp import reproject, Resampling
    if not np.isfinite([lon, lat, sigma_m]).all() or not -180 <= lon < 180 or not -90 < lat < 90 or sigma_m < 0:
        raise ValueError("finite supported longitude, latitude and nonnegative smoothing required")
    n = int(pixels_per_degree)
    if n < 3:
        raise ValueError("at least three pixels per degree required")
    west, south = int(np.floor(lon)), int(np.floor(lat))
    row, col = int(np.floor((south + 1 - lat) * n)), int(np.floor((lon - west) * n))
    dy = 111320. / n
    dx = dy * np.cos(np.deg2rad(lat))
    sy, sx = sigma_m / dy, sigma_m / dx
    by, bx = int(np.ceil(3 * sy)) + 1, int(np.ceil(3 * sx)) + 1
    left, top = west + (col - bx) / n, south + 1 - (row - by) / n
    right, bottom = left + (2 * bx + 1) / n, top - (2 * by + 1) / n
    # Two extra target pixels contain all interpolation neighbours at our sites.
    pad = 2. / n
    if left - pad < -180 or right + pad > 180 or bottom - pad < -90 or top + pad > 90:
        raise ValueError("native-source halo across the dateline/pole is not supported")
    tiles = [[w, s] for w in range(int(np.floor(left - pad)), int(np.floor(right + pad)) + 1)
             for s in range(int(np.floor(bottom - pad)), int(np.floor(top + pad)) + 1)]
    result = dict(dsm_m=np.nan, terrain_supported=False, dzdx_east=np.nan, dzdy_north=np.nan,
                  terrain_slope=np.nan, terrain_tiles=tiles, terrain_missing_tiles=[])
    with ExitStack() as stack:
        sources = []
        for w, s in tiles:
            path = load_source(w, s)
            if path is None:
                result["terrain_missing_tiles"].append([w, s])
            else:
                src = stack.enter_context(rasterio.open(path))
                if src.crs != rasterio.crs.CRS.from_epsg(4326) or src.transform.b != 0 or src.transform.d != 0:
                    raise ValueError("expected north-up geographic Copernicus DSM source")
                sources.append(src)
        if result["terrain_missing_tiles"]:
            result["terrain_reason"] = "missing_native_neighbor"
            return result
        rx, ry = min(src.res[0] for src in sources), min(src.res[1] for src in sources)
        origin_x, origin_y = sources[0].transform.c, sources[0].transform.f
        ml = origin_x + np.floor((left - 2 * rx - origin_x) / rx) * rx
        mr = origin_x + np.ceil((right + 2 * rx - origin_x) / rx) * rx
        mb = origin_y + np.floor((bottom - 2 * ry - origin_y) / ry) * ry
        mt = origin_y + np.ceil((top + 2 * ry - origin_y) / ry) * ry
        native, transform = merge(sources, bounds=(ml, mb, mr, mt), res=(rx, ry),
                                  dtype="float32", nodata=np.nan, resampling=Resampling.nearest)
        native_valid = np.isfinite(native[0]) & (native[0] > -500) & (native[0] < 9000)
        native[0] = np.where(native_valid, native[0], np.nan)
        patch = np.full((2 * by + 1, 2 * bx + 1), np.nan, dtype=np.float32)
        reproject(source=native[0], destination=patch, src_transform=transform,
                  src_crs="EPSG:4326", src_nodata=np.nan, dst_crs="EPSG:4326", dst_nodata=np.nan,
                  dst_transform=Affine(1 / n, 0, left, 0, -1 / n, top), resampling=Resampling.bilinear)
        # GDAL otherwise renormalizes interpolation around nodata. A separate
        # validity field (zero is real missing support, not masked nodata) keeps
        # a genuinely absent contributing elevation from being silently filled.
        fraction = np.zeros_like(patch)
        reproject(source=native_valid.astype(np.float32), destination=fraction,
                  src_transform=transform, src_crs="EPSG:4326", src_nodata=None,
                  dst_crs="EPSG:4326", dst_nodata=0.,
                  dst_transform=Affine(1 / n, 0, left, 0, -1 / n, top), resampling=Resampling.bilinear)
        patch[fraction < 1. - 1e-6] = np.nan
    patch = np.where((patch > -500) & (patch < 9000), patch, np.nan).astype(float)
    result["dsm_m"] = float(patch[by, bx])
    if not np.isfinite(patch).all():
        result["terrain_reason"] = "source_nodata"
        return result
    smooth = gaussian_filter(patch, sigma=(sy, sx), mode="nearest", truncate=3.) if sigma_m else patch
    east = (smooth[by, bx + 1] - smooth[by, bx - 1]) / (2 * dx)
    north = -(smooth[by + 1, bx] - smooth[by - 1, bx]) / (2 * dy)
    result.update(terrain_supported=True, terrain_reason="native_mosaic_then_area_resample",
                  dzdx_east=float(east), dzdy_north=float(north),
                  terrain_slope=float(np.degrees(np.arctan(np.hypot(east, north)))))
    return result


def terrain_with_halo(load_tile, lon, lat, sigma_m=500.):
    """Query a north-up one-degree pixel-area DSM using all needed real tiles.

    ``load_tile(west, south)`` returns a square array or None. Only a three-sigma
    window plus the gradient stencil is assembled, not a full multi-tile mosaic.
    At the date line, neighbouring longitudes wrap. Missing neighbours, source
    nodata, and the polar boundary remain unsupported. Height is the un-smoothed
    center pixel; gradients use the same fixed 500 m smoothing as Phase C.
    """
    if not np.isfinite([lon, lat, sigma_m]).all() or not -180 <= lon < 180 or not -90 < lat < 90 or sigma_m < 0:
        raise ValueError("finite supported longitude, latitude and nonnegative smoothing required")
    west, south = int(np.floor(lon)), int(np.floor(lat))
    center = load_tile(west, south)
    if center is None:
        raise ValueError("central terrain tile is unavailable")
    center = np.asarray(center)
    if center.ndim != 2 or center.shape[0] != center.shape[1] or center.shape[0] < 3:
        raise ValueError("square one-degree terrain tile required")
    n = center.shape[0]
    row, col = int(np.floor((south + 1 - lat) * n)), int(np.floor((lon - west) * n))
    dy = 111320. / n
    dx = dy * np.cos(np.deg2rad(lat))
    sy, sx = sigma_m / dy, sigma_m / dx
    by, bx = int(np.ceil(3 * sy)) + 1, int(np.ceil(3 * sx)) + 1
    if by >= n or bx >= n:
        raise ValueError("terrain window exceeds one degree at this latitude")
    rr, cc = np.arange(row - by, row + by + 1), np.arange(col - bx, col + bx + 1)
    patch = np.full((len(rr), len(cc)), np.nan)
    used, missing = [], []
    result = dict(dsm_m=float(center[row, col]), terrain_supported=False,
                  dzdx_east=np.nan, dzdy_north=np.nan, terrain_slope=np.nan,
                  terrain_tiles=used, terrain_missing_tiles=missing)
    for dr in np.unique(rr // n):
        ridx = np.flatnonzero(rr // n == dr)
        for dc in np.unique(cc // n):
            cidx = np.flatnonzero(cc // n == dc)
            w, s = (west + int(dc) + 180) % 360 - 180, south - int(dr)
            used.append([w, s])
            z = center if dr == 0 and dc == 0 else load_tile(w, s) if -90 <= s < 90 else None
            if z is None:
                missing.append([w, s])
                continue
            if np.shape(z) != (n, n):
                raise ValueError("neighbour terrain resolution differs from center tile")
            patch[np.ix_(ridx, cidx)] = np.asarray(z)[np.ix_(rr[ridx] % n, cc[cidx] % n)]
    if missing or not np.isfinite(patch).all():
        result["terrain_reason"] = "missing_neighbor" if missing else "source_nodata"
        return result
    smooth = gaussian_filter(patch, sigma=(sy, sx), mode="nearest", truncate=3.) if sigma_m else patch
    east = (smooth[by, bx + 1] - smooth[by, bx - 1]) / (2 * dx)
    north = -(smooth[by + 1, bx] - smooth[by - 1, bx]) / (2 * dy)
    result.update(terrain_supported=True, terrain_reason="complete_real_window",
                  dzdx_east=float(east), dzdy_north=float(north),
                  terrain_slope=float(np.degrees(np.arctan(np.hypot(east, north)))))
    return result
