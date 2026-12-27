"""Low-cloud amounts seen by weather observers against the corrections of the total amount (docs/SYNOP_LOW_PLAN.md). fetch K N | score"""
import sys, io, glob, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
U = "https://noaa-global-hourly-pds.s3.amazonaws.com"; YR = range(1991, 2020)


def one(a):
    import requests
    y, s = a
    for k in range(5):
        try:
            r = requests.get(f"{U}/{y}/{s}099999.csv", timeout=120)
            if r.status_code in (403, 404): return None
            r.raise_for_status(); break
        except Exception as e: err = e; time.sleep(3 * (k + 1))  # noqa: BLE001
    else: print("OUT FAIL", y, s, str(err)[:80], flush=True); return None
    d = pd.read_csv(io.StringIO(r.text), dtype=str, low_memory=False, usecols=lambda c: c in ("STATION", "DATE", "LATITUDE", "LONGITUDE", "ELEVATION", "REPORT_TYPE", "GF1"))
    if "GF1" not in d: return None
    t = pd.to_datetime(d.DATE); d = d[t.dt.month.isin([4, 5, 6, 7, 8, 9, 10, 11]) & (t.dt.minute == 0) & t.dt.hour.isin([0, 3, 6]) & d.REPORT_TYPE.str.startswith("FM-12", na=False) & d.GF1.notna()].copy(); d["t"] = pd.to_datetime(d.DATE) + pd.Timedelta(hours=9); d = d[d.t.dt.month.between(5, 10)]
    if not len(d): return None
    g = d.GF1.str.split(",", expand=True); d["N"], d["Nh"], d["cl"], d["cm"], d["ch"] = (pd.to_numeric(g[i], errors="coerce") for i in (0, 3, 5, 9, 11)); return d.drop_duplicates("t")[["STATION", "LATITUDE", "LONGITUDE", "ELEVATION", "t", "N", "Nh", "cl", "cm", "ch"]]


def fetch(k, n):
    L = [(y, s) for s in range(47401, 47992) for y in YR][int(k)::int(n)]
    with ThreadPoolExecutor(12) as ex: D = [x for x in ex.map(one, L) if x is not None]
    d = pd.concat(D, ignore_index=True); Path("o").mkdir(exist_ok=True); d.to_pickle(f"o/o_{k}.pkl"); print("OUT", k, "files", len(D), "reports", len(d), "low genus codes", d.cl.value_counts(dropna=False).head(12).to_dict(), "amounts", d.Nh.value_counts(dropna=False).head(12).to_dict())


if __name__ == "__main__": fetch(*sys.argv[2:4]) if sys.argv[1] == "fetch" else __import__("synop_score").score()
