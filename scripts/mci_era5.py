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
           "precip": ["total_precipitation", "tp"]}
G = 9.80665


def pick(ds, key, dims):
    names = [v for v in ALIASES[key] if v in ds.data_vars and set(dims) <= set(ds[v].dims)]
    if len(names) != 1:
        raise ValueError(f"{key}: {names}")
    return names[0]


class Source:
    def __init__(self):
        o = dict(chunks=None, storage_options={"token": "anon"})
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

    def index(self, ids):
        iy, ix = np.divmod(np.asarray(ids, np.int64), 1440)
        return self.ym[iy], self.xm[ix]

    def _ml(self, var, t):
        return self.ml[var].sel(time=t, hybrid=mci.LEVELS).transpose("hybrid", "latitude", "longitude").values

    def _sf(self, t):
        return self.sf[self.p].sel(time=t).transpose("latitude", "longitude").values

    def fetch(self, t, ids):
        """Heights (m) and cloud fraction (L, K), precip mm/h (K,) for columns ids at time t."""
        t = np.datetime64(pd.Timestamp(t), "ns")
        fz = self.pool.submit(self._ml, self.z, t)
        fc = self.pool.submit(self._ml, self.c, t)
        fp = self.pool.submit(self._sf, t)
        ys, xs = self.index(ids)
        h = (fz.result()[:, ys, xs] / G).astype(np.float32)
        c = fc.result()[:, ys, xs].astype(np.float32)
        p = (fp.result()[ys, xs] * 1000.0).astype(np.float32)
        return h, c, p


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
    need = mci.slots([1991, 2020])[[0, 200]]
    rep["coverage_ok"] = bool(all(np.datetime64(t, "ns") in s.ml.time.values and np.datetime64(t, "ns") in s.sf.time.values
                                  for t in need))
    ids = mci.col_id(np.array([473, 473]), np.array([1373, 1374]))  # Tenerife area
    reads = []
    for t in mci.slots([1995])[:3]:
        a = time.perf_counter(); h, c, p = s.fetch(t, ids); reads.append(time.perf_counter() - a)
        rep.setdefault("sample", dict(slot=str(t), h_bottom_top=[float(h[-1, 0]), float(h[0, 0])],
                                      cloud_max=float(np.nanmax(c)), precip=p.tolist()))
    rep["seconds_per_slot"] = reads
    rep["levels_read"] = [int(mci.LEVELS[0]), int(mci.LEVELS[-1]), len(mci.LEVELS)]
    (out / "probe.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    probe(ap.parse_args().out)
