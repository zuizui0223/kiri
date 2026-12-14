"""ERA5 thermodynamics with explicit units, reference phase and support.

Pressure is the mean of adjacent hybrid half-level pressures a + b * sp,
using contemporaneous surface pressure and coefficients from GRIB metadata:
https://confluence.ecmwf.int/pages/viewpage.action?pageId=158636068

Humidity is e / es over liquid water (including supercooled liquid water),
using the ECMWF Metview Tetens expression and its vapour-pressure equation:
https://confluence.ecmwf.int/pages/viewpage.action?pageId=228881853
It is not ERA5's archived mixed-phase pressure-level RH. Supersaturation is
retained; saturation deficit es - e is signed, in Pa. Neither quantity is
observed station humidity or direct evidence of cloud-droplet interception.
"""
from __future__ import annotations

import numpy as np

from kiri import mci


EPSILON = 0.621981  # R_dry / R_vapour, ECMWF Metview convention.
THERMODYNAMIC_VERSION = "era5_model_level_water_phase_v1"
THERMODYNAMIC_FIELDS = ("temperature_k", "specific_humidity_kg_kg", "pressure_pa",
                        "cloud_liquid_kg_kg", "cloud_ice_kg_kg", "omega_pa_s")
REFERENCE_URLS = {
    "hybrid_pressure": "https://confluence.ecmwf.int/pages/viewpage.action?pageId=158636068",
    "hybrid_level_table": "https://confluence.ecmwf.int/spaces/UDOC/pages/108117123/L137%2Bmodel%2Blevel%2Bdefinitions",
    "water_humidity": "https://confluence.ecmwf.int/pages/viewpage.action?pageId=228881853",
}


def hybrid_coefficients(attrs, level_count=137):
    """Read full-precision a [Pa] and b from the actual GRIB_pv metadata."""
    pv = np.asarray(attrs.get("GRIB_pv", []), dtype=np.float64)
    expected = 2 * (level_count + 1)
    if pv.shape != (expected,) or not np.isfinite(pv).all():
        raise ValueError(f"finite GRIB_pv with {expected} coefficients required")
    a, b = np.split(pv, 2)
    if ((a < 0).any() or (b < 0).any() or (b > 1).any()
            or a[0] != 0 or b[0] != 0 or a[-1] != 0 or b[-1] != 1):
        raise ValueError("invalid hybrid coefficients or top/surface boundary")
    return a.copy(), b.copy()


def hybrid_pressure(surface_pressure_pa, a_pa, b, levels):
    """Return level x column pressure [Pa] for one-based model level numbers.

    Missing or nonphysical surface pressures remain NaN. The 10--120 kPa
    surface-pressure envelope also rejects an accidental hPa input. It is
    deliberately broader than terrestrial surface pressures in this pilot.
    No standard-atmosphere height-to-pressure substitution is used.
    """
    sp, a, b = (np.asarray(v, dtype=np.float64) for v in (surface_pressure_pa, a_pa, b))
    requested = np.asarray(levels)
    if sp.ndim != 1 or a.ndim != 1 or b.shape != a.shape or len(a) < 3:
        raise ValueError("surface vector and matching hybrid half-level vectors required")
    if (not np.isfinite(a).all() or not np.isfinite(b).all()
            or (a < 0).any() or (b < 0).any() or (b > 1).any()):
        raise ValueError("invalid hybrid coefficients")
    if (requested.ndim != 1 or not len(requested) or not np.isfinite(requested).all()
            or not np.equal(requested, np.floor(requested)).all()):
        raise ValueError("integer model level numbers required")
    level = requested.astype(int)
    if (level < 1).any() or (level >= len(a)).any() or (np.diff(level) <= 0).any():
        raise ValueError("model levels must be unique increasing numbers from 1 to N")
    usable = np.isfinite(sp) & (sp >= 10000.) & (sp <= 120000.)
    half = a[:, None] + b[:, None] * np.where(usable, sp, np.nan)[None, :]
    usable &= (np.diff(half, axis=0) > 0).all(axis=0)
    pressure = (half[level - 1] + half[level]) * .5
    return np.where(usable[None, :], pressure, np.nan)


def water_humidity(temperature_k, specific_humidity_kg_kg, pressure_pa):
    """Water-reference RH [fraction] and signed saturation deficit [Pa]."""
    t, q, p = np.broadcast_arrays(*[np.asarray(v, dtype=float) for v in
                                   (temperature_k, specific_humidity_kg_kg, pressure_pa)])
    good = (np.isfinite(t) & (t >= 150.) & (t <= 350.)
            & np.isfinite(q) & (q >= 0.) & (q <= .1)
            & np.isfinite(p) & (p > 0.) & (p <= 120000.))
    t, q, p = (np.where(good, v, np.nan) for v in (t, q, p))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        es = 611.21 * np.exp(17.502 * (t - 273.16) / (t - 32.19))
        e = p * q / (EPSILON + (1. - EPSILON) * q)
        rh = e / es
    good &= np.isfinite(es) & (es > 0) & (es < p) & np.isfinite(e) & (e < p)
    return {"relative_humidity_water": np.where(good, rh, np.nan),
            "saturation_deficit_water_pa": np.where(good, es - e, np.nan)}


def _profile_value(h, values, z):
    """Linear interpolation using only endpoints with positive weight.

    This avoids an invalid unneeded neighbouring level contaminating an
    exact-level query. h is descending and is validated by the caller.
    Below the lowest level the lowest value is returned for explicit use
    only above actual model ground. Above the top read level remains NaN.
    """
    nlevel, npoint = h.shape
    upper = np.clip((h > z[None, :]).sum(axis=0) - 1, 0, nlevel - 2)
    lower = upper + 1
    columns = np.arange(npoint)
    hu, hl = h[upper, columns], h[lower, columns]
    vu, vl = values[upper, columns], values[lower, columns]
    with np.errstate(invalid="ignore", divide="ignore"):
        wl = np.clip((hu - z) / (hu - hl), 0., 1.)
    wu = 1. - wl
    good = ((wu <= 1e-12) | np.isfinite(vu)) & ((wl <= 1e-12) | np.isfinite(vl))
    value = np.where(wu > 1e-12, vu * wu, 0.) + np.where(wl > 1e-12, vl * wl, 0.)
    below, above = z < h[-1], z > h[0]
    value = np.where(below, values[-1], value)
    good = np.where(below, np.isfinite(values[-1]), good) & ~above
    return np.where(good, value, np.nan), below, above


def collocate_thermodynamics(lon, lat, elevation_m, column_ids, h, surface_m,
                             profiles, base_supported=None):
    """Estimate station-height thermal fields, with strict ground support.

    Temperature, humidity mass fractions and omega are linear in height;
    pressure is log-linear in height. Each is then bilinearly combined,
    before computing water-reference RH and es-e from combined T, q and p.
    Any positive-weight corner below its own actual model ground, above the
    available profile, or lacking a required interpolation endpoint blocks
    all thermal predictors. There is no horizontal renormalization, below-
    ground extrapolation, or clipping of negative condensate to zero.
    """
    lon, lat, z = (np.asarray(v, dtype=float) for v in (lon, lat, elevation_m))
    cols = np.asarray(column_ids, dtype=np.int64)
    h, ground = np.asarray(h, dtype=float), np.asarray(surface_m, dtype=float)
    if lon.ndim != 1 or lon.shape != lat.shape or lon.shape != z.shape:
        raise ValueError("point coordinates must be matching vectors")
    if (not np.isfinite(lon).all() or not np.isfinite(lat).all()
            or (np.abs(lon) > 180).any() or (np.abs(lat) > 90).any()):
        raise ValueError("finite geographic station coordinates required")
    if cols.ndim != 1 or not len(cols) or (np.diff(cols) <= 0).any():
        raise ValueError("column ids must be nonempty unique sorted values")
    if h.ndim != 2 or h.shape[0] < 2 or h.shape[1] != len(cols) or ground.shape != (len(cols),):
        raise ValueError("thermal height or surface shape mismatch")
    if set(profiles) != set(THERMODYNAMIC_FIELDS):
        raise ValueError(f"exact thermal field set required: {THERMODYNAMIC_FIELDS}")
    fields = {name: np.asarray(profiles[name], dtype=float) for name in THERMODYNAMIC_FIELDS}
    if any(value.shape != h.shape for value in fields.values()):
        raise ValueError("thermal profile shape mismatch")
    profile_good = np.isfinite(h).all(0) & (np.diff(h, axis=0) < 0).all(0) & np.isfinite(ground)
    # Bad source values become missing, not plausible-looking zero humidity.
    for name, value in fields.items():
        valid = np.isfinite(value)
        if name == "temperature_k":
            valid &= (value >= 150.) & (value <= 350.)
        elif name.endswith("_kg_kg"):
            valid &= (value >= 0.) & (value <= .1)
        elif name == "pressure_pa":
            valid &= (value > 0.) & (value <= 120000.)
            profile_good &= (np.diff(value, axis=0) > 0).all(0)
        fields[name] = np.where(valid, value, np.nan)
    ids, weights = mci.bilinear_corners(lon, lat)
    result = {name: np.zeros(len(z), dtype=float) for name in THERMODYNAMIC_FIELDS}
    audit_keys = ("thermodynamic_below_ground_weight", "thermodynamic_below_lowest_weight",
                  "thermodynamic_above_profile_weight", "thermodynamic_invalid_source_weight")
    audit = {name: np.zeros(len(z), dtype=float) for name in audit_keys}
    supported = np.isfinite(z)
    if base_supported is not None:
        base = np.asarray(base_supported, dtype=bool)
        if base.shape != z.shape:
            raise ValueError("base-supported shape mismatch")
        supported &= base
    geometry_supported = np.isfinite(z)
    for corner in range(4):
        j = np.minimum(np.searchsorted(cols, ids[corner]), len(cols) - 1)
        present = cols[j] == ids[corner]
        needed, weight = weights[corner] > 1e-12, weights[corner]
        geometry_good = present & np.isfinite(ground[j]) & np.isfinite(h[:, j]).all(0)
        geometry_supported &= ~needed | geometry_good
        below_ground, below_lowest, above = z < ground[j], z < h[-1, j], z > h[0, j]
        local_good = present & profile_good[j] & ~above
        for name, value in fields.items():
            source = value[:, j]
            if name == "pressure_pa":
                with np.errstate(invalid="ignore", divide="ignore"):
                    source = np.log(source)
            query, _, _ = _profile_value(h[:, j], source, z)
            if name == "pressure_pa":
                query = np.exp(query)
            local_good &= np.isfinite(query)
            result[name] += np.where(needed & np.isfinite(query), weight * query, 0.)
        for key, mask in zip(audit_keys, (below_ground, below_lowest, above, ~local_good)):
            audit[key] += np.where(needed, weight * mask, 0.)
        supported &= ~needed | (local_good & ~below_ground)
    result = {name: np.where(supported, value, np.nan) for name, value in result.items()}
    humidity = water_humidity(result["temperature_k"], result["specific_humidity_kg_kg"], result["pressure_pa"])
    supported &= np.isfinite(humidity["relative_humidity_water"]) & np.isfinite(humidity["saturation_deficit_water_pa"])
    result.update(humidity)
    result = {name: np.where(supported, value, np.nan) for name, value in result.items()}
    result.update({name: np.where(geometry_supported, value, np.nan) for name, value in audit.items()})
    result["thermodynamic_supported"] = supported
    return result
