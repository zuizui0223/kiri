"""Observation-height support routes, NOT diagnosed fog formation types."""
import numpy as np

AT_HEIGHT=["era5_rh_at_2m","era5_cloud_fraction_at_2m","era5_lwc_at_2m"]
CONTEXT=AT_HEIGHT+["era5_max_rh_near","era5_cloud_fraction_near",
    "era5_max_lwc_near","era5_max_iwc_near","era5_nearest_liquid_level_offset_m",
    "solar_hour_sin","solar_hour_cos"]
SURFACE=["surface_t_K","surface_depression_K","wind10_ms",
    "solar_hour_sin","solar_hour_cos","era5_lowest_temperature_K",
    "era5_lowest_rh_water","era5_lowest_cloud_fraction","era5_lowest_lwc"]

def route(d):
    direct=np.isfinite(d[AT_HEIGHT].to_numpy(float)).all(axis=1)
    offset=d.era5_lowest_height_offset_m.to_numpy(float)
    if np.any(direct&(offset>2.+1e-6)):
        raise ValueError("direct sample below lowest level")
    return np.where(direct,"height_bracketed",np.where(offset>2.+1e-6,
        "below_lowest_center","unresolved_height"))

def usable_features(training,requested):
    """Remove only structurally unavailable columns using training rows.

    All-missing features cannot support a learned split. Retain any feature
    with at least one finite observation (including a constant finite value
    with missingness), and do not consult calibration/test covariates.
    """
    if not len(training) or not requested or len(set(requested))!=len(requested):
        raise ValueError("invalid route feature request")
    available=[];dropped=[];counts={}
    for f in requested:
        a=training[f].to_numpy(float)
        if np.isinf(a).any():raise ValueError("infinite training feature "+f)
        n=int(np.isfinite(a).sum());counts[f]=n
        (available if n else dropped).append(f)
    if not available:raise ValueError("no train-supported features")
    return available,dropped,counts
