"""ERA5 access for KIRI-MCI: ARCO model-level geopotential + cloud fraction, surface precipitation.
Probe mode records variables, chunking, time coverage and measured read time per slot."""
import argparse
import hashlib
import json
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import xarray as xr
from kiri import mci

MODEL = "gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1"
SURFACE = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ALIASES = {"geopotential": ["geopotential", "z"],
           "cloud": ["fraction_of_cloud_cover", "cloud_cover", "cc"],
           "precip": ["total_precipitation", "tp"],
           "u": ["u_component_of_wind", "u"],
           "v": ["v_component_of_wind", "v"],
           "temperature_k": ["temperature", "t"],
           "specific_humidity_kg_kg": ["specific_humidity", "q"],
           "cloud_liquid_kg_kg": ["specific_cloud_liquid_water_content", "clwc"],
           "cloud_ice_kg_kg": ["specific_cloud_ice_water_content", "ciwc"],
           "omega_pa_s": ["vertical_velocity", "w"],
           "surface_pressure": ["surface_pressure", "sp"]}
G = 9.80665
# Observed converted ERA5 values include -1.86e-6 to -3.73e-6 mm at dry
# points. This numerical tolerance is 10,000 times below the 0.1 mm dry
# threshold. Larger negatives remain invalid; their magnitudes are audited.
PRECIP_NEGATIVE_ROUNDOFF_TOL_MM = 1e-5


def normalise_precipitation(values):
    """Zero bounded numerical negatives; preserve missingness and QC evidence.

    ECMWF guidance for tiny negative converted ERA5 precipitation:
    https://forum.ecmwf.int/t/negative-values-in-era5-precipitation-data/1636
    This does not establish which conversion step generated an ARCO value.
    """
    raw = np.asarray(values, dtype=float)
    finite = np.isfinite(raw)
    small = finite & (raw < 0) & (raw >= -PRECIP_NEGATIVE_ROUNDOFF_TOL_MM)
    invalid = finite & (raw < -PRECIP_NEGATIVE_ROUNDOFF_TOL_MM)
    clean = raw.copy()
    clean[small] = 0.
    clean[invalid | ~finite] = np.nan
    qc = dict(tolerance_mm_h=PRECIP_NEGATIVE_ROUNDOFF_TOL_MM,
              roundoff_clipped_columns=int(small.sum()),
              invalid_negative_columns=int(invalid.sum()),
              nonfinite_columns=int((~finite).sum()),
              raw_min_mm_h=float(raw[finite].min()) if finite.any() else None)
    return clean, qc


def coverage_checkpoints(years):
    """Real start/end checkpoints in every requested year, not array offsets."""
    return pd.DatetimeIndex([pd.Timestamp(f"{int(y)}-{md}")
                             for y in sorted(set(years))
                             for md in ("01-01T00:00:00", "12-31T21:00:00")])


def valid_columns(h, c, p):
    h, c, p = np.asarray(h), np.asarray(c), np.asarray(p)
    return (np.isfinite(h).all(0) & (np.diff(h, axis=0) < 0).all(0)
            & np.isfinite(c).all(0) & (c >= -1e-6).all(0) & (c <= 1 + 1e-6).all(0)
            & np.isfinite(p) & (p >= -1e-6))


def pick(ds, key, dims):
    names = [v for v in ALIASES[key] if v in ds.data_vars and set(dims) <= set(ds[v].dims)]
    if len(names) != 1:
        raise ValueError(f"{key}: {names}")
    return names[0]


class Source:
    def __init__(self, thermodynamics=False):
        # Honour a configured HTTPS proxy without weakening TLS validation.
        o = dict(chunks=None, storage_options={"token": "anon", "session_kwargs": {"trust_env": True}})
        self.ml = xr.open_zarr(MODEL, **o)
        self.sf = xr.open_zarr(SURFACE, **o)
        self.z = pick(self.ml, "geopotential", ("time", "hybrid"))
        self.c = pick(self.ml, "cloud", ("time", "hybrid"))
        self.p = pick(self.sf, "precip", ("time",))
        if self.ml[self.z].attrs.get("units") not in ("m**2 s**-2", "m^2 s^-2", "m2 s-2"):
            raise ValueError("geopotential units")
        if self.sf[self.p].attrs.get("units") not in ("m", "metres", "meters"):
            raise ValueError("precipitation units")
        self.lat = self.ml.latitude.values; self.lon = self.ml.longitude.values
        if not (np.array_equal(self.lat, self.sf.latitude.values) and np.array_equal(self.lon, self.sf.longitude.values)):
            raise ValueError("model and surface grids differ")
        iy = np.rint((self.lat + 90) * 4).astype(int); ix = np.rint(np.mod(self.lon, 360) * 4).astype(int) % 1440
        if len(set(iy)) != 721 or len(set(ix)) != 1440:
            raise ValueError("unexpected source grid")
        self.ym = np.empty(721, int); self.xm = np.empty(1440, int)
        self.ym[iy] = np.arange(721); self.xm[ix] = np.arange(1440)
        self.thermodynamics = bool(thermodynamics)
        self.thermodynamic_metadata = None
        if self.thermodynamics:
            self._configure_thermodynamics()
        self.pool = ThreadPoolExecutor(3)
        self._ground_by_year = {}
        self.last_precip_qc = {}
        self.last_thermodynamic_qc = {}

    def _configure_thermodynamics(self):
        """Validate actual units, level coordinates and source hybrid metadata."""
        from kiri.mci_thermodynamics import hybrid_coefficients, THERMODYNAMIC_VERSION, REFERENCE_URLS
        if not np.array_equal(self.ml.hybrid.values, np.arange(1, 138)):
            raise ValueError("thermal extraction requires the complete ERA5 L137 coordinate")
        fields = ("temperature_k", "specific_humidity_kg_kg", "cloud_liquid_kg_kg",
                  "cloud_ice_kg_kg", "omega_pa_s")
        self.thermal_names = {key: pick(self.ml, key, ("time", "hybrid")) for key in fields}
        allowed = {"temperature_k": ("K", "kelvin"),
                   "specific_humidity_kg_kg": ("kg kg**-1", "kg kg-1", "kg/kg"),
                   "cloud_liquid_kg_kg": ("kg kg**-1", "kg kg-1", "kg/kg"),
                   "cloud_ice_kg_kg": ("kg kg**-1", "kg kg-1", "kg/kg"),
                   "omega_pa_s": ("Pa s**-1", "Pa s-1", "Pa/s")}
        variables, reference = {}, None
        for key, name in self.thermal_names.items():
            data = self.ml[name]
            if set(data.dims) != {"time", "hybrid", "latitude", "longitude"}:
                raise ValueError(f"unexpected model-level thermal dimensions: {name}")
            if data.attrs.get("units") not in allowed[key]:
                raise ValueError(f"unexpected thermal units: {name}: {data.attrs.get('units')}")
            coeff = hybrid_coefficients(data.attrs)
            pv = np.concatenate(coeff)
            if reference is not None and not np.array_equal(pv, reference):
                raise ValueError("model-level thermal fields have different hybrid coefficients")
            reference = pv
            variables[key] = dict(name=name, units=data.attrs["units"], dims=list(data.dims),
                                  chunks=[int(x) for x in (data.encoding.get("chunks") or [])],
                                  param_id=data.attrs.get("GRIB_paramId"))
        self.hybrid_a, self.hybrid_b = coeff
        self.sp = pick(self.sf, "surface_pressure", ("time", "latitude", "longitude"))
        sp = self.sf[self.sp]
        if set(sp.dims) != {"time", "latitude", "longitude"} or sp.attrs.get("units") != "Pa":
            raise ValueError("surface pressure must be a time/latitude/longitude field in Pa")
        variables["surface_pressure_pa"] = dict(name=self.sp, units=sp.attrs["units"], dims=list(sp.dims),
                                                chunks=[int(x) for x in (sp.encoding.get("chunks") or [])])
        self.thermodynamic_metadata = dict(
            version=THERMODYNAMIC_VERSION, model_source=MODEL, surface_source=SURFACE,
            variables=variables, full_levels=[int(x) for x in mci.LEVELS],
            hybrid_coefficient_origin="GRIB_pv on each actual model-level variable; exact equality checked",
            hybrid_coefficients_sha256=hashlib.sha256(reference.astype("<f8").tobytes()).hexdigest(),
            pressure_formula="p_half=a+b*sp; p_full=(p_half_above+p_half_below)/2",
            pressure_units="Pa", pressure_height_interpolation="log-linear",
            humidity_phase="liquid water, also below freezing; not mixed phase",
            humidity_definition="e/es; e=p*q/(0.621981+(1-0.621981)*q)",
            saturation_pressure_pa="611.21*exp(17.502*(T-273.16)/(T-32.19))",
            saturation_deficit_units="Pa; signed es-e, supersaturation retained",
            omega_definition="pressure tendency Pa/s; positive downward, not geometric m/s",
            ground_policy="no extrapolation below any positive-weight corner's actual model ground",
            below_lowest_policy="nearest level only above actual model ground; weight reported",
            condensate_policy="negative values remain invalid; no numerical clipping",
            references=REFERENCE_URLS,
            declared_valid_time={kind: {key: ds.attrs.get(key) for key in ("valid_time_start", "valid_time_stop")}
                                 for kind, ds in (("model", self.ml), ("surface", self.sf))})

    def index(self, ids):
        iy, ix = np.divmod(np.asarray(ids, np.int64), 1440)
        return self.ym[iy], self.xm[ix]

    def _ml(self, var, t):
        return self.ml[var].sel(time=t, hybrid=mci.LEVELS).transpose("hybrid", "latitude", "longitude").values

    def _sf(self, t):
        return self.sf[self.p].sel(time=t).transpose("latitude", "longitude").values

    def _selected_ml(self, var, t, ys, xs):
        # Paired vectorized indexing selects only requested columns before
        # materialization. Global source chunks still require decompression,
        # but no completed future retains a full global 50-level field.
        return (self.ml[var].sel(time=t, hybrid=mci.LEVELS)
                .isel(latitude=xr.DataArray(ys, dims="column"),
                      longitude=xr.DataArray(xs, dims="column"))
                .transpose("hybrid", "column").values)

    def _selected_surface(self, var, t, ys, xs):
        return (self.sf[var].sel(time=t)
                .isel(latitude=xr.DataArray(ys, dims="column"),
                      longitude=xr.DataArray(xs, dims="column"))
                .transpose("column").values)

    def fetch(self, t, ids):
        """Heights (m) and cloud fraction (L, K), precip mm/h (K,) for columns ids at time t."""
        t = np.datetime64(pd.Timestamp(t), "ns")
        ys, xs = self.index(ids)
        fz = self.pool.submit(self._selected_ml, self.z, t, ys, xs)
        fc = self.pool.submit(self._selected_ml, self.c, t, ys, xs)
        fp = self.pool.submit(self._sf, t)
        h = (fz.result() / G).astype(np.float32)
        c = fc.result().astype(np.float32)
        p, self.last_precip_qc = normalise_precipitation(fp.result()[ys, xs] * 1000.0)
        p = p.astype(np.float32)
        return h, c, p

    def surface_height(self, t, ids):
        """Actual model orography, cached and checked for consistency by year."""
        year = pd.Timestamp(t).year
        if year not in self._ground_by_year:
            names = [name for name in ("geopotential_at_surface", "surface_geopotential", "geopotential_surface", "geopotential")
                     if name in self.sf and set(self.sf[name].dims) in
                     ({"time", "latitude", "longitude"}, {"latitude", "longitude"})]
            if len(names) != 1:
                raise ValueError(f"unambiguous actual surface geopotential required: {names}")
            a = self.sf[names[0]]
            if a.attrs.get("units") not in ("m**2 s**-2", "m^2 s^-2", "m2 s-2", "m**2/s**2"):
                raise ValueError("surface geopotential units")
            if "time" in a.dims:
                a = a.sel(time=np.datetime64(pd.Timestamp(t), "ns"))
            value = a.transpose("latitude", "longitude").values / G
            if self._ground_by_year:
                first = next(iter(self._ground_by_year.values()))
                if not np.allclose(first, value, atol=.025, rtol=0, equal_nan=True):
                    raise ValueError("model orography changed between sampled years")
            self._ground_by_year[year] = value.astype(np.float32)
        ys, xs = self.index(ids)
        return self._ground_by_year[year][ys, xs]

    def fetch_features(self, t, ids):
        """Cloud/wind profiles and optionally T, q, pressure, condensate, omega."""
        stamp = np.datetime64(pd.Timestamp(t), "ns")
        ys, xs = self.index(ids)
        names = {key: pick(self.ml, key, ("time", "hybrid")) for key in ("u", "v")}
        h, c, p = self.fetch(stamp, ids)
        if self.thermodynamics:
            names.update(self.thermal_names)
        futures = {key: self.pool.submit(self._selected_ml, name, stamp, ys, xs)
                   for key, name in names.items()}
        pressure_future = self.pool.submit(self._selected_surface, self.sp, stamp, ys, xs) if self.thermodynamics else None
        ground = self.surface_height(stamp, ids)
        result = dict(h=h, c=c, u=futures["u"].result(), v=futures["v"].result(),
                      precip_mm_h=p, surface_m=ground)
        if self.thermodynamics:
            from kiri.mci_thermodynamics import hybrid_pressure
            fields = {key: futures[key].result() for key in self.thermal_names}
            sp = pressure_future.result()
            fields["pressure_pa"] = hybrid_pressure(sp, self.hybrid_a, self.hybrid_b, mci.LEVELS)
            self.last_thermodynamic_qc = {
                key: dict(nonfinite_values=int((~np.isfinite(value)).sum()),
                          negative_values=int((value < 0).sum()),
                          min=float(np.min(value[np.isfinite(value)])) if np.isfinite(value).any() else None,
                          max=float(np.max(value[np.isfinite(value)])) if np.isfinite(value).any() else None)
                for key, value in {**fields, "surface_pressure_pa": sp}.items()}
            result["thermodynamics"] = fields
        return result

    def close(self):
        self.pool.shutdown(wait=True)
        self.ml.close()
        self.sf.close()


def probe(out):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter(); s = Source(); opened = time.perf_counter() - t0
    def info(ds, v):
        a = ds[v]
        return dict(name=v, dims=list(a.dims), shape=list(a.shape), dtype=str(a.dtype), units=a.attrs.get("units"),
                    chunks=[int(x) for x in (a.encoding.get("chunks") or a.encoding.get("preferred_chunks", {}).values() or [])],
                    compressor=str(a.encoding.get("compressor") or a.encoding.get("compressors")))
    rep = dict(model=MODEL, surface=SURFACE, open_s=opened,
               model_time=[str(s.ml.time.values[0]), str(s.ml.time.values[-1])],
               surface_time=[str(s.sf.time.values[0]), str(s.sf.time.values[-1])],
               hybrid=[int(s.ml.hybrid.values[0]), int(s.ml.hybrid.values[-1]), int(s.ml.hybrid.size)],
               variables=dict(geopotential=info(s.ml, s.z), cloud=info(s.ml, s.c), precip=info(s.sf, s.p)),
               model_vars=sorted(s.ml.data_vars), surface_vars_sample=sorted(s.sf.data_vars)[:80])
    rep["declared_valid_time"] = {"model": {k: s.ml.attrs.get(k) for k in ("valid_time_start", "valid_time_stop")},
                                  "surface": {k: s.sf.attrs.get(k) for k in ("valid_time_start", "valid_time_stop")}}
    ids = mci.col_id(np.array([473, 473]), np.array([1373, 1374]))  # Tenerife area
    reads = []
    for t in mci.slots([1995])[:3]:
        a = time.perf_counter(); h, c, p = s.fetch(t, ids); reads.append(time.perf_counter() - a)
        rep.setdefault("sample", dict(slot=str(t), h_bottom_top=[float(h[-1, 0]), float(h[0, 0])],
                                      cloud_max=float(np.nanmax(c)), precip=p.tolist()))
    rep["seconds_per_slot"] = reads
    rep["levels_read"] = [int(mci.LEVELS[0]), int(mci.LEVELS[-1]), len(mci.LEVELS)]
    coverage = []
    for t in coverage_checkpoints(range(1991, 2021)):
        rec = dict(slot=t.isoformat(), status="failed")
        try:
            h, c, p = s.fetch(t, ids)
            ok = valid_columns(h, c, p)
            rec.update(status="ok" if ok.all() else "invalid_values", valid_columns=int(ok.sum()), columns=len(ids),
                       profile_valid_columns=int(valid_columns(h, c, np.zeros_like(p)).sum()),
                       precipitation_qc=s.last_precip_qc.copy())
        except Exception as exc:
            rec["error"] = repr(exc)
        coverage.append(rec)
        print(json.dumps({"coverage_checkpoint": rec}), flush=True)
    rep["coverage_checkpoints"] = coverage
    rep["coverage_ok"] = all(r["status"] == "ok" for r in coverage)
    rep["precipitation_negative_roundoff_tolerance_mm_h"] = PRECIP_NEGATIVE_ROUNDOFF_TOL_MM
    rep["coverage_scope"] = "actual finite start/end-year profile reads at probe columns; not exhaustive global/time coverage"
    s.close()
    (out / "probe.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))
    if not rep["coverage_ok"]:
        raise RuntimeError("one or more actual coverage checkpoints failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    probe(ap.parse_args().out)
