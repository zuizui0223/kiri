"""How many Landsat 5 and 7 scenes (May-October) the public archive holds over the 43 test areas."""
import sys
from pathlib import Path
import numpy as np, requests
sys.path.insert(0, str(Path(__file__).resolve().parent)); import modis250 as md  # noqa: E402,E702
R = {}
for k, (nm, w, s, e, n) in md.AR.items():
    c = {}
    for p in ("landsat-5", "landsat-7", "landsat-8"):
        u, b, d = "https://planetarycomputer.microsoft.com/api/stac/v1/search", dict(collections=["landsat-c2-l2"], bbox=[w, s, e, n], datetime="1984-01-01T00:00:00Z/2021-12-31T23:59:59Z", limit=500, query={"platform": {"in": [p]}}), set()
        while u:
            j = requests.post(u, json=b, timeout=120).json(); d |= {f["properties"]["datetime"][:10] for f in j["features"] if "red" in f["assets"] and "swir16" in f["assets"] and 5 <= int(f["properties"]["datetime"][5:7]) <= 10}; x = [q for q in j.get("links", []) if q["rel"] == "next"]; u, b = (x[0]["href"], {**b, **(x[0].get("body") or {})}) if x and j["features"] else (None, b)
        c[p] = len(d); c[p + "y"] = len({q[:4] for q in d})
    R[k] = c; print("OUT", k, c, flush=True)
for p in ("landsat-5", "landsat-7", "landsat-8"): v = [c[p] for c in R.values()]; print("OUT", p, "days per area: min, median, max", min(v), int(np.median(v)), max(v))
