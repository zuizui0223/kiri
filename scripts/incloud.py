"""Share of daytime hours when a slope of Kyushu is inside the cloud (docs/INCLOUD_PLAN.md). ky YEAR | airports | fetch | fit | build"""
import io, sys, glob, re, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
BOX = (27.0, 35.0, 128.5, 132.5); HO = {23: 8, 1: 10.5, 3: 12, 6: 15}
H = ("https://mesonet.agron.iastate.edu", "https://iem.weather.im")


def pixels():
    import slope_japan as sj
    q = np.load("p/px.npz"); la, lo = sj.latc(q["i"]), sj.lonc(q["j"]); k = (la > BOX[0]) & (la < BOX[1]) & (lo > BOX[2]) & (lo < BOX[3]); return q, np.flatnonzero(k), la, lo


def ky(year):
    """Kyushu part of the daily daytime classes (V1.3.1), one file per year."""
    import slope_v1 as sv
    q, k, la, lo = pixels(); C = np.array_split(np.arange(len(q["z"])), sv.NCH); Y, T = [], []
    for f in sorted(glob.glob(f"y/**/m_{year}-*.npz", recursive=True)):
        m = re.search(r"m_(\d{4}-\d\d)", f)[1]; t = np.load(f)["t"]; o = np.full((len(t), len(k)), 255, np.uint8)
        for c, ix in enumerate(C):
            g = np.isin(k, ix, assume_unique=True)
            if g.any(): o[:, g] = np.load(str(Path(f).parent / f"c{c}_{m}.npz"))["y"][:, k[g] - ix[0]]
        Y.append(o); T.append(t)
    Path("ky").mkdir(exist_ok=True); Y, T = np.concatenate(Y), np.concatenate(T); np.savez_compressed(f"ky/ky_{year}.npz", y=Y, t=T, k=k); print("OUT", year, Y.shape, "low %.3f hidden %.3f snow %.3f unknown %.3f" % tuple(float((Y == c).mean()) for c in (1, 2, 3, 255)))


def airports():
    import requests
    r = next(x for x in (requests.get(h + "/geojson/network/JP__ASOS.geojson", timeout=60) for h in H) if x.ok); S = pd.DataFrame([dict(station=str(f["properties"].get("sid", f.get("id"))), lon=f["geometry"]["coordinates"][0], lat=f["geometry"]["coordinates"][1], elev=f["properties"].get("elevation"), a=str(f["properties"].get("archive_begin"))[:10], b=str(f["properties"].get("archive_end"))[:10], online=f["properties"].get("online")) for f in r.json()["features"]]); S = S[S.lat.between(26, 35.2) & S.lon.between(127, 133.5)]; R = []
    for s in S.station:
        for y in (2021, 2025):
            p = [("station", s), ("data", "metar"), ("data", "skyc1"), ("data", "skyl1"), ("year1", y), ("month1", 7), ("day1", 1), ("year2", y), ("month2", 7), ("day2", 31), ("tz", "UTC"), ("format", "onlycomma"), ("missing", "M"), ("direct", "no"), ("report_type", 3), ("report_type", 4)]
            try: r = requests.get(H[0] + "/cgi-bin/request/asos.py", params=p, timeout=200); a = pd.read_csv(io.StringIO(r.text), comment="#", dtype=str)
            except Exception as e: print("OUT fail", s, y, str(e)[:60]); continue  # noqa: BLE001
            t = pd.to_datetime(a.valid, errors="coerce") if len(a) else pd.Series([], dtype="datetime64[ns]"); h = t[t.dt.minute == 0].dt.hour if len(a) else t; R.append(dict(station=s, y=y, n=len(a), h23=int((h == 23).sum()), h1=int((h == 1).sum()), h3=int((h == 3).sum()), h6=int((h == 6).sum()), h18=int((h == 18).sum()), sky=round(float(a.skyc1.notna().mean()), 2) if len(a) else 0)); time.sleep(2)
    print("OUT\n" + S.round(2).to_string()); print("OUT\n" + pd.DataFrame(R).to_string())


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; {"ky": lambda: ky(a[0]), "airports": airports}[c]()
