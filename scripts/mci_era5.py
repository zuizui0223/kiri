"""ERA5 access for KIRI-MCI: ARCO model-level geopotential + cloud fraction, surface precipitation.
Probe mode records variables, chunking, time coverage and measured read time per slot."""
import argparse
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
           "v": ["v_component_of_wind", "v"]}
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
    def __init__(self):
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
        self.pool = ThreadPoolExecutor(3)
        self._ground_by_year = {}
        self.last_precip_qc = {}

    def index(self, ids):
        iy, ix = np.divmod(np.asarray(ids, np.int64), 1440)
        return self.ym[iy], self.xm[ix]

    def _ml(self, var, t):
        return self.ml[var].sel(time=t, hybrid=mci.LEVELS).transpose("hybrid", "latitude", "longitude").values

    def _sf(self, t):
        return self.sf[self.p].sel(time=t).transpose("latitude", "longitude").values

    def _selected_ml(self, var, t, ys, xs):
        # Extract in the worker so completed futures retain point columns only.
        return self._ml(var, t)[:, ys, xs].copy()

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
        """Profiles for cloud and wind, precipitation and actual model surface."""
        stamp = np.datetime64(pd.Timestamp(t), "ns")
        ys, xs = self.index(ids)
        names = {key: pick(self.ml, key, ("time", "hybrid")) for key in ("u", "v")}
        h, c, p = self.fetch(stamp, ids)
        futures = {key: self.pool.submit(self._selected_ml, name, stamp, ys, xs)
                   for key, name in names.items()}
        ground = self.surface_height(stamp, ids)
        return dict(h=h, c=c, u=futures["u"].result(), v=futures["v"].result(),
                    precip_mm_h=p, surface_m=ground)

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
