"""Real fog, ninth stage: near-surface weather of the 5 km JMA model on top of the ERA5 model (docs/REALFOG9_PLAN.md)."""
import glob, sys, time
from pathlib import Path
import numpy as np, pandas as pd
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
lo = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5))); si = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
SITE = {60: ("Yakushima", 331, 1200), 58: ("Aso", 356, 4000), 59: ("Kirishima", 111, 1500), 101: ("Kuju", 143, 2000), 68: ("Daisen", 305, 1900), 93: ("Hotaka", 10, 2800), 80: ("Bandai", 178, 7800), 74: ("Rausu", 331, 8000)}
YEARS = {60: (2024, 2026), 58: (2023, 2026), 59: (2023, 2026), 101: (2015, 2018), 68: (2024, 2026), 93: (2023, 2025), 80: (2024, 2026), 74: (2023, 2025)}
VAR = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "surface_pressure", "precipitation", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "wind_speed_10m", "wind_direction_10m", "shortwave_radiation"]


def centre(no, P):
    la, lo_ = P[no]; _, a, d = SITE[no]; return la + d * np.cos(np.radians(a)) / 111200, lo_ + d * np.sin(np.radians(a)) / (111320 * np.cos(np.radians(la)))


def fetch():
    """MSM hourly at the middle of the eight slopes and the four cells around it."""
    import cloudline as c, msm
    L = []
    for no in SITE:
        la, lo_ = centre(no, c.POS)
        for y in range(max(YEARS[no][0], 2016), YEARS[no][1] + 1):
            p = [(la, lo_), (la + .05, lo_), (la - .05, lo_), (la, lo_ + .0625), (la, lo_ - .0625)]; j = msm.call([a for a, _ in p], [b for _, b in p], f"{y}-01-01", f"{y}-12-31" if y < 2026 else "2026-12-29", VAR)
            if j is None: print("OUT failed", no, y); continue
            for k, q in enumerate(j): h = q["hourly"]; L.append(pd.DataFrame({**{v: np.array(h[v], float) for v in VAR}, "t": pd.to_datetime(h["time"]), "no": no, "k": k, "zs": q.get("elevation")}))
            print("OUT", SITE[no][0], y, "cells", len({(round(q["latitude"], 3), round(q["longitude"], 3)) for q in j}), "model elevation", [round(float(q["elevation"])) for q in j], "filled %.3f" % L[-1].temperature_2m.notna().mean(), flush=True); time.sleep(20)
    Path("ms").mkdir(exist_ok=True); D = pd.concat(L, ignore_index=True); D[VAR] = D[VAR].astype(np.float32); D.to_pickle("ms/msm.pkl"); print("OUT rows", len(D))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
