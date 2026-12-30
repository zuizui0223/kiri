"""Hourly JMA MSM (5 km; pressure levels 0.1 degree) at points through the Open-Meteo historical forecast archive (CC BY 4.0), for docs/REALFOG9_PLAN.md."""
import glob, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, requests
U = "https://historical-forecast-api.open-meteo.com/v1/forecast"; LEV = (1000, 975, 950, 925, 900, 850, 800, 700, 600, 500)
SFC = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "surface_pressure", "precipitation", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "wind_speed_10m", "wind_direction_10m", "shortwave_radiation"]
PL = [f"{v}_{p}hPa" for v in ("temperature", "relative_humidity", "geopotential_height", "cloud_cover", "wind_speed", "wind_direction") for p in LEV]


def call(la, lo, a, b, var, **k):
    for i in range(12):
        try: r = requests.get(U, params=dict(latitude=",".join(f"{v:.4f}" for v in np.atleast_1d(la)), longitude=",".join(f"{v:.4f}" for v in np.atleast_1d(lo)), start_date=a, end_date=b, hourly=",".join(var), models="jma_msm", timezone="GMT", wind_speed_unit="ms", cell_selection="nearest", elevation=",".join(["nan"] * len(np.atleast_1d(la))), **k), timeout=(10, 40))
        except requests.RequestException as e: print("OUT retry", str(e)[:60], flush=True); time.sleep(3); continue
        if r.status_code == 200: j = r.json(); return j if isinstance(j, list) else [j]
        print("OUT HTTP", r.status_code, r.text[:200], flush=True)
        if r.status_code == 429: time.sleep(65)
        elif r.status_code == 400: return None
        else: time.sleep(5)
    return None


def probe():
    """From when, and which variables."""
    for y in (2020, 2021, 2022, 2023, 2024, 2025, 2026):
        j = call(30.32, 130.56, f"{y}-07-10", f"{y}-07-10", SFC + PL)
        if j: h = j[0]["hourly"]; n = {k: sum(v is not None for v in h[k]) for k in h if k != "time"}; print("OUT", y, "grid", round(j[0]["latitude"], 3), round(j[0]["longitude"], 3), "elevation", j[0].get("elevation"), "filled hours by variable", {k: v for k, v in n.items() if k in SFC}, "levels", {v: [n[f"{v}_{p}hPa"] for p in LEV] for v in ("temperature", "relative_humidity", "geopotential_height", "cloud_cover", "wind_speed")}, flush=True)
    j = call(30.32, 130.56, "2025-07-10", "2025-07-10", SFC + PL); h = j[0]["hourly"]; print("OUT RH 850", h["relative_humidity_850hPa"]); print("OUT Z 850", h["geopotential_height_850hPa"]); print("OUT low", h["cloud_cover_low"]); print("OUT t2", h["temperature_2m"])


def store():
    """What the open bucket of the same archive holds for the JMA model."""
    import re
    B = "https://openmeteo.s3.amazonaws.com/"
    def ls(pre, d="/", tok=None):
        r = requests.get(B, params={"list-type": 2, "prefix": pre, **({"delimiter": d} if d else {}), "max-keys": 1000, **({"continuation-token": tok} if tok else {})}, timeout=60).text; return re.findall("<CommonPrefixes><Prefix>(.*?)</Prefix>", r), re.findall("<Key>(.*?)</Key>.*?<Size>(.*?)</Size>", r, re.S), re.findall("<NextContinuationToken>(.*?)</", r)
    print("OUT data/jma*", [p for p in ls("data/jma")[0]]); P = ls("data/jma_msm/")[0]; print("OUT variables", len(P), P[:80])
    for v in ("temperature_2m", "dew_point_2m", "relative_humidity_2m", "cloud_cover_low", "wind_u_component_10m", "precipitation", "static", "surface_pressure", "relative_humidity_850hPa"): f = ls(f"data/jma_msm/{v}/")[1]; print("OUT", v, len(f), f[:3], f[-3:], "GB %.2f" % (sum(int(b) for _, b in f) / 1e9))


BK = "https://openmeteo.s3.amazonaws.com/data/jma_msm/"; BV = ("temperature_2m", "relative_humidity_2m", "precipitation", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "wind_u_component_10m", "wind_v_component_10m")


def chunk(v, n):
    """One variable of one 114-hour chunk for Japan (latitude, longitude, hour) from the open bucket."""
    import omfiles, tempfile, os
    for i in range(5):
        try: r = requests.get(BK + (v if n is None else f"{v}/chunk_{n}.om"), timeout=300); r.raise_for_status(); break
        except requests.RequestException as e: print("OUT retry", v, n, str(e)[:60], flush=True); time.sleep(5)
    with tempfile.NamedTemporaryFile(suffix=".om", delete=False) as f: f.write(r.content)
    a = np.asarray(omfiles.OmFileReader(f.name)[:], np.float32); os.unlink(f.name); return a if a.ndim == 3 or a.shape[-1] != 114 else a.reshape(505, 481, 114)   # older files keep the grid in one dimension



def upper():
    """What the open bucket holds of the pressure levels of the JMA model."""
    import re, omfiles
    B = "https://openmeteo.s3.amazonaws.com/"
    def ls(pre, d="/", tok=None):
        r = requests.get(B, params={"list-type": 2, "prefix": pre, **({"delimiter": d} if d else {}), "max-keys": 1000, **({"continuation-token": tok} if tok else {})}, timeout=60).text; return re.findall("<CommonPrefixes><Prefix>(.*?)</Prefix>", r), re.findall("<Key>(.*?)</Key>.*?<Size>(.*?)</Size>", r, re.S)
    P = ls("data/jma_msm_upper_level/")[0]; print("OUT variables", len(P), [p.split("/")[-2] for p in P])
    for p in P:
        if any(v in p for v in ("relative_humidity_850", "temperature_900", "geopotential_height_900", "static", "relative_humidity_925", "cloud_cover_900", "vertical")): f = ls(p)[1]; n = [int(re.search(r"chunk_(\d+)", a)[1]) for a, _ in f if "chunk_" in a]; print("OUT", p.split("/")[-2], len(f), f[:1], f[-1:], "GB %.2f" % (sum(int(b) for _, b in f) / 1e9), "from chunk", min(n, default=None))
    r = requests.get(B + "data/jma_msm_upper_level/static/meta.json", timeout=60); print("OUT meta", r.status_code, re.sub(r"\s+", " ", r.text)[:900])


def omtest():
    """One chunk of the bucket: shape, time length, terrain, against the interface at Yakushima."""
    import omfiles
    B = "https://openmeteo.s3.amazonaws.com/data/jma_msm/"; print("OUT omfiles", getattr(omfiles, "__version__", "?"), [k for k in dir(omfiles) if k[0] != "_"]); print("OUT meta", requests.get(B + "static/meta.json", timeout=60).text)
    for v in ("static/HSURF.om", "temperature_2m/chunk_4300.om"): open(v.split("/")[-1], "wb").write(requests.get(B + v, timeout=300).content)
    R = getattr(omfiles, "OmFileReader", None) or omfiles.OmFilePyReader; z = R("HSURF.om"); x = R("chunk_4300.om"); print("OUT shapes", z.shape, x.shape, "chunks", getattr(x, "chunks", None)); Z = np.asarray(z[:]).squeeze(); print("OUT terrain", Z.shape, "max", np.nanmax(Z), "corner", Z.reshape(-1)[:3]); t0 = time.time(); a = np.asarray(x[:]); print("OUT read", a.shape, a.dtype, "%.1f s" % (time.time() - t0), "missing %.3f" % np.isnan(a).mean(), "mean", np.nanmean(a))
    n = min(a.shape, key=lambda v: abs(v - 114)); print("OUT time length", n, "start", pd.Timestamp(4300 * n * 3600, unit="s"))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
