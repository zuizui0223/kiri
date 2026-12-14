"""Point features for an hourly MCI calibration pilot.

Cloud cover is a predictor, not observed point immersion. The four columns
must support the target height; no hidden renormalization across missing
columns is allowed in this calibration panel. Heights use station metadata,
with DSM discrepancy retained separately by the acquisition script.
"""
from __future__ import annotations
import numpy as np
from kiri import mci


def upslope_velocity(u, v, dzdx_east, dzdy_north):
    """Signed terrain-following velocity index in m/s; positive is uphill."""
    return np.asarray(u) * np.asarray(dzdx_east) + np.asarray(v) * np.asarray(dzdy_north)


def collocate_profiles(lon, lat, elevation_m, column_ids, h, c, u, v,
                       precip_mm_h, surface_m, thermodynamics=None):
    """Bilinear column interpolation at each station's own absolute height.

    Profiles are level x column, top to bottom; column_ids sorted ascending.
    A below-lowest substitution is explicit and is not called below-ground.
    Surface geopotential is an independent, actual ERA5 surface field.
    """
    lon, lat, z = (np.asarray(x, float) for x in (lon, lat, elevation_m))
    cols = np.asarray(column_ids, np.int64)
    if lon.shape != lat.shape or lon.shape != z.shape or lon.ndim != 1:
        raise ValueError("point coordinates must be matching vectors")
    if not np.isfinite(lon).all() or not np.isfinite(lat).all() or np.any(np.abs(lat) > 90) or np.any(np.abs(lon) > 180):
        raise ValueError("finite geographic station coordinates required")
    if len(cols) == 0 or np.any(np.diff(cols) <= 0):
        raise ValueError("column ids must be nonempty, unique and sorted")
    h, c, u, v = (np.asarray(a, float) for a in (h, c, u, v))
    p, ground = np.asarray(precip_mm_h, float), np.asarray(surface_m, float)
    if h.shape != c.shape or h.shape != u.shape or h.shape != v.shape or h.shape[1] != len(cols):
        raise ValueError("profile shape mismatch")
    if p.shape != (len(cols),) or ground.shape != (len(cols),):
        raise ValueError("surface shape mismatch")
    column_good = (np.isfinite(h).all(0) & (np.diff(h, axis=0) < 0).all(0)
                   & np.isfinite(c).all(0) & (c >= -1e-6).all(0) & (c <= 1 + 1e-6).all(0)
                   & np.isfinite(u).all(0) & np.isfinite(v).all(0)
                   & np.isfinite(ground))
    ids, weights = mci.bilinear_corners(lon, lat)
    keys = ("raw_cf", "lowest_level_cf", "u_at_height", "v_at_height",
            "precip_mm_h_model", "model_surface_m", "below_lowest_weight")
    result = {k: np.zeros(len(z), float) for k in keys}
    supported = np.isfinite(z)
    rain_supported = np.ones(len(z), bool)
    for corner in range(4):
        j = np.searchsorted(cols, ids[corner])
        j = np.minimum(j, len(cols) - 1)
        present = cols[j] == ids[corner]
        needed = weights[corner] > 1e-12
        cc, below, above = mci.profile_at(h[:, j], np.clip(c[:, j], 0, 1), z)
        uu, _, _ = mci.profile_at(h[:, j], u[:, j], z)
        vv, _, _ = mci.profile_at(h[:, j], v[:, j], z)
        good = present & column_good[j] & ~above & np.isfinite(cc) & np.isfinite(uu) & np.isfinite(vv)
        supported &= ~needed | good
        rain_supported &= ~needed | (np.isfinite(p[j]) & (p[j] >= -1e-6))
        values = (cc, c[-1, j], uu, vv, np.maximum(p[j], 0), ground[j], below.astype(float))
        for key, value in zip(keys, values):
            result[key] += np.where(needed & np.isfinite(value), value * weights[corner], 0.)
    for key in keys:
        result[key] = np.where(supported, result[key], np.nan)
    result["precip_mm_h_model"] = np.where(rain_supported, result["precip_mm_h_model"], np.nan)
    result["height_above_model_m"] = z - result["model_surface_m"]
    result["below_model_surface"] = np.where(supported, z < result["model_surface_m"], False)
    result["wind_speed"] = np.hypot(result["u_at_height"], result["v_at_height"])
    result["profile_supported"] = supported
    if thermodynamics is not None:
        from kiri.mci_thermodynamics import collocate_thermodynamics
        result.update(collocate_thermodynamics(lon, lat, z, cols, h, ground,
                                               thermodynamics, base_supported=supported))
    return result
