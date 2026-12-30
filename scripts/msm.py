"""Hourly JMA MSM (5 km; pressure levels 0.1 degree) at points through the Open-Meteo historical forecast archive (CC BY 4.0), for docs/REALFOG9_PLAN.md."""
import glob, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, requests
U = "https://historical-forecast-api.open-meteo.com/v1/forecast"; LEV = (1000, 975, 950, 925, 900, 850, 800, 700, 600, 500)
SFC = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "surface_pressure", "precipitation", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "wind_speed_10m", "wind_direction_10m", "shortwave_radiation"]
PL = [f"{v}_{p}hPa" for v in ("temperature", "relative_humidity", "geopotential_height", "cloud_cover", "wind_speed", "wind_direction") for p in LEV]


def call(la, lo, a, b, var, **k):
    for i in range(6):
        try: r = requests.get(U, params=dict(latitude=",".join(f"{v:.4f}" for v in np.atleast_1d(la)), longitude=",".join(f"{v:.4f}" for v in np.atleast_1d(lo)), start_date=a, end_date=b, hourly=",".join(var), models="jma_msm", timezone="GMT", wind_speed_unit="ms", cell_selection="nearest", elevation=",".join(["nan"] * len(np.atleast_1d(la))), **k), timeout=120)
        except requests.RequestException as e: print("OUT retry", str(e)[:60], flush=True); time.sleep(10); continue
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


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
