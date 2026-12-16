"""Reconstruct the Yakushima 5-km sections for all paired stations and hours.

Run as python -m scripts.lee_paths from the Kiri bundle. Terrain is DSM (m),
in source-to-target order every 100 horizontal metres. The wind at the target
DSM sets the bearing for each snapshot. T (K), p (Pa), q (kg kg-1) and cf
are at the source DSM + agl (m). D is the Bolton liquid LCL above the source
(m) for valid hours. Target u, v and speed are in m s-1. target_lwc is
the ERA5 grid-mean specific cloud liquid water content (kg kg-1), target_cf
the corresponding cloud fraction, both at target DSM for context only.
Columns alternate A and B in each original pair, UTC hours index the rows.
"""
import csv
from pathlib import Path

import numpy as np
import rasterio

from scripts.parcel_lcl import bolton


def read_week(path, month):
    """Join hourly files without relying on duplicated metadata from other sets."""
    pieces = []
    for part in range(4):
        with np.load(f"{path}/{month:02d}_{part}.npz") as f:
            pieces.append(dict(f))
    result = {}
    for k in pieces[0]:
        if k in ("ids", "level", "pv"):
            result[k] = pieces[0][k]
            for other in pieces[1:]:
                np.testing.assert_array_equal(other[k], result[k])
        else:
            result[k] = np.concatenate([piece[k] for piece in pieces])
    times = np.datetime64(f"2020-{month:02d}-01T00") + np.arange(168)
    np.testing.assert_array_equal(result["utc"], times)
    assert np.all(np.diff(result["ids"]) > 0)
    return result


def sample(ids, heights, fields, lon, lat, alt):
    """Vertical interpolation in each column, then bilinear interpolation in space."""
    x, y, h = np.broadcast_arrays(lon * 4, (lat + 90) * 4, alt,
                                   np.empty((len(heights), 1)))[:3]
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    t = np.arange(len(heights))[:, None]
    out = np.zeros((len(fields), *x.shape))
    assert np.all(np.diff(heights, axis=-1) < 0)
    for dr in (0, 1):
        for dc in (0, 1):
            corner = (iy + dr) * 1440 + ix + dc
            j = np.searchsorted(ids, corner)
            np.testing.assert_array_equal(ids[j], corner)
            weight = (1 - abs(y - iy - dr)) * (1 - abs(x - ix - dc))
            k = np.sum(heights[t, j] > h[..., None], axis=-1)
            k = np.clip(k, 1, heights.shape[-1] - 1)
            above = heights[t, j, k - 1].astype(float)
            below = heights[t, j, k].astype(float)
            fraction = (h - below) / (above - below)
            fraction[((fraction < 0) | (fraction > 1)) & (weight > 0)] = np.nan
            for m, variable in enumerate(fields):
                low = variable[t, j, k].astype(float)
                high = variable[t, j, k - 1].astype(float)
                out[m] += weight * (low + fraction * (high - low))
    return out


def terrain_sections(u, v, lat, lon, row, col, h, distance):
    """Stationary straight paths at the hourly bearing used in the lift analysis."""
    with rasterio.open("dem/N30E130.tif") as f:
        assert f.shape == (1200, 1200) and f.crs.to_epsg() == 4326
        np.testing.assert_allclose(f.xy(0, 0), (130, 31), rtol=0, atol=1e-10)
        a = f.read(1).astype(float)
        dx, dy = f.transform.a, -f.transform.e
    z = (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:]) / 4
    np.testing.assert_allclose(z[row, col], h, rtol=0, atol=1e-4)
    np.testing.assert_allclose(lon, 130 + dx * (col + .5), rtol=0, atol=1e-10)
    np.testing.assert_allclose(lat, 31 - dy * (row + .5), rtol=0, atol=1e-10)
    angle = np.arctan2(-u.astype(float), -v.astype(float))
    dlat = np.cos(angle) / 111132
    dlon = np.sin(angle) / (111320 * np.cos(np.radians(lat)))
    remaining = distance[-1] - distance
    r = row[:, None] - (dlat / dy)[..., None] * remaining
    c = col[:, None] + (dlon / dx)[..., None] * remaining
    assert r.min() >= 0 and c.min() >= 0
    assert r.max() < z.shape[0] - 1 and c.max() < z.shape[1] - 1
    i, j = r.astype(int), c.astype(int)
    a, b = r - i, c - j
    top = z[i, j] * (1 - b) + z[i, j + 1] * b
    bottom = z[i + 1, j] * (1 - b) + z[i + 1, j + 1] * b
    terrain = top * (1 - a) + bottom * a
    terrain[..., -1] = h  # match target float32 DSM representation
    assert np.all(np.isfinite(terrain))
    return terrain, lon + dlon * remaining[0], lat + dlat * remaining[0]


def build(month):
    with open("horizon/pair_check.csv") as f:
        sites = [r for r in csv.DictReader(f) if r["retained"] == "1"]
    def field(name, dtype=float):
        return np.array([r[name] for r in sites], dtype=dtype)
    row, col, pair = [field(k, int) for k in ("row", "col", "pair")]
    lon, lat, h = [field(k) for k in ("lon", "lat", "dsm")]
    assert len(pair) == 124 and len(np.unique(pair)) == 62
    np.testing.assert_array_equal(pair[::2], pair[1::2])
    assert np.all(field("exact_share_50")[::2] >= .70)
    assert np.all(field("exact_share_50")[1::2] <= .10)
    raw, wind, sky = [read_week(k, month) for k in ("raw", "wind", "sourceair")]
    for k in ("ids", "level", "utc"):
        np.testing.assert_array_equal(raw[k], wind[k])
    np.testing.assert_array_equal(raw["level"], np.arange(91, 138))
    np.testing.assert_array_equal(sky["level"], np.arange(109, 138))
    u, v, target_lwc, target_cf = sample(
        raw["ids"], raw["height_gpm"],
        (wind["u"], wind["v"], raw["clwc_kgkg"], raw["cf"]), lon, lat, h
    ).astype("f4")
    assert np.isfinite(u + v + target_lwc + target_cf).all()
    assert target_lwc.min() >= 0 and target_cf.min() >= 0 and target_cf.max() <= 1
    speed = np.hypot(u, v)
    distance = np.arange(0, 5001, 100)
    terrain, x, y = terrain_sections(u, v, lat, lon, row, col, h, distance)
    origin = terrain[..., 0]
    rise = terrain[..., -1] - origin
    peak = np.max(terrain, axis=2) - origin
    a, b = sky["pv"]
    ph = a + sky["sp"][..., None] * b
    pressure = (ph[..., :-1] + ph[..., 1:]) / 2
    assert np.all(np.diff(pressure, axis=-1) > 0)
    common = dict(utc=raw["utc"], pair=pair, lat=lat, lon=lon, distance_m=distance,
                  terrain=terrain, u=u, v=v, speed=speed, target_lwc=target_lwc,
                  target_cf=target_cf)
    for agl in (100, 200):
        p, T, q, cf = sample(sky["ids"], sky["z"],
                             (pressure, sky["T"], sky["q"], sky["cf"]),
                             x, y, origin + agl)
        valid = (speed >= 1) & (q > 0) & np.isfinite(p + T + q + cf)
        D = np.full_like(p, np.nan)
        D[valid] = bolton(p[valid], T[valid], q[valid])
        clear = valid & (cf < .05) & (D > 0)
        net = clear & (rise >= D)
        ridge = clear & ~net & (peak >= D)
        flags = dict(valid=valid, clear=clear, net=net, ridge=ridge)
        with np.load(f"lift/sources_{month:02d}_5_{agl}.npz") as previous:
            for k, arr in dict(pair=pair, **flags).items():
                np.testing.assert_array_equal(arr, previous[k], err_msg=k)
            for k, arr, tol in (("peak", peak, 1e-6), ("rise", rise, 1e-6),
                                ("cloud", cf, 1e-7), ("lcl", D, 1e-4),
                                ("speed", speed, 1e-6)):
                np.testing.assert_allclose(arr, previous[k], atol=tol, rtol=0, err_msg=k)
        suffix = "" if agl == 100 else "_200"
        out = Path(f"lee/paths_{month:02d}{suffix}.npz")
        out.parent.mkdir(exist_ok=True)
        np.savez_compressed(out, **common, **flags, agl=agl, p=p, T=T, q=q, cf=cf, D=D)
        print(out, "verified", {k: int(v.sum()) for k, v in flags.items()})


if __name__ == "__main__":
    for month in (2, 7):
        build(month)
