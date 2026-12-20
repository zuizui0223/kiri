"""Feasibility: range-read AHI L2 windows (h5py+fsspec), fixed-grid navigation, L2 start date, ERA5 cloud base."""
import re, time, requests, numpy as np
B = "https://noaa-himawari9.s3.amazonaws.com"
def keys(prefix):
    r = requests.get(f"{B}/?list-type=2&prefix={prefix}&delimiter=/", timeout=60)
    return re.findall(r"<Prefix>([^<]+)</Prefix>", r.text)[1:], re.findall(r"<Key>([^<]+)</Key>", r.text)
for y in ("2022", "2023"):
    m, _ = keys(f"AHI-L2-FLDK-Clouds/{y}/")
    print("MONTHS", y, m[:3], len(m))
m, _ = keys("AHI-L2-FLDK-Clouds/2023/01/")
print("DAYS 2023-01", m[:3], len(m))

def nav(lon, lat, sub=140.7, cfac=20466275, lfac=20466275, coff=2750.5, loff=2750.5):
    """CGMS fixed-grid navigation (2 km full disk)."""
    r_eq, r_pol, h = 6378.137, 6356.7523, 42164.0
    la, lo = np.radians(lat), np.radians(lon - sub)
    c_lat = np.arctan((r_pol ** 2 / r_eq ** 2) * np.tan(la))
    rl = r_pol / np.sqrt(1 - (r_eq ** 2 - r_pol ** 2) / r_eq ** 2 * np.cos(c_lat) ** 2)
    r1 = h - rl * np.cos(c_lat) * np.cos(lo); r2 = -rl * np.cos(c_lat) * np.sin(lo); r3 = rl * np.sin(c_lat)
    rn = np.sqrt(r1 ** 2 + r2 ** 2 + r3 ** 2)
    x = np.degrees(np.arctan(-r2 / r1)); y = np.degrees(np.arcsin(-r3 / rn))
    col = coff + x * cfac / 2 ** 16; row = loff + y * lfac / 2 ** 16
    return int(round(row)) - 1, int(round(col)) - 1
import fsspec, h5py
_, ks = keys("AHI-L2-FLDK-Clouds/2024/07/15/0300/")
fs = fsspec.filesystem("http", block_size=2 ** 20)
for k in ks:
    if "CHGT" not in k and "CMSK" not in k and "CPHS" not in k:
        continue
    t0 = time.time()
    with fs.open(f"{B}/{k}") as fh, h5py.File(fh) as f:
        names = list(f.keys())
        d = f["Latitude"]
        print("FILE", k.split("/")[-1][:9], "vars", len(names), "shape", d.shape, "chunks", d.chunks, "comp", d.compression,
              "StartRow", f["StartRow"][()] if "StartRow" in f else None)
        for lon, lat, name in ((139.5, 36.75, "Nikko"), (120.96, 23.49, "Yushan"), (130.26, 32.74, "Unzen")):
            r, c = nav(lon, lat)
            la = f["Latitude"][r - 1:r + 2, c - 1:c + 2]; lo = f["Longitude"][r - 1:r + 2, c - 1:c + 2]
            print("NAV", name, r, c, float(la[1, 1]), float(lo[1, 1]))
        for v in ("CldTopHght", "CldTopPresLow", "CldOptDpth", "CloudMask", "CloudMaskBinary", "CloudProbability", "CloudPhase", "CldPhase"):
            if v in f:
                print("VAR", v, f[v].dtype, f[v].chunks, f[v][r, c], dict((a, f[v].attrs[a]) for a in list(f[v].attrs)[:6]))
        print("NAMES", [n for n in names if not n.startswith(("Min", "Max", "Mean", "Std"))][:40])
    print("SECONDS", round(time.time() - t0, 1))
import xarray as xr
ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"})
print("ERA5 cbh", [v for v in ds.data_vars if "base" in v or "cloud" in v][:20])
