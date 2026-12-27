"""NASA GIBS daily VIIRS true colour over Japan: layers, speed, and whether the 16-day ground track repeats across years."""
import re, time, io, requests, numpy as np, pandas as pd
from PIL import Image
U = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"; t = requests.get(U, params=dict(SERVICE="WMS", REQUEST="GetCapabilities", VERSION="1.3.0"), timeout=120).text; N = re.findall(r"<Name>([^<]+)</Name>", t); print("OUT layers", len(N), [n for n in N if "VIIRS_NOAA2" in n and "TrueColor" in n], [n for n in N if "rbit" in n and ("NOAA" in n)])
for n in ("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "VIIRS_NOAA21_CorrectedReflectance_TrueColor"): m = re.search(n + r"</Name>.*?<Dimension[^>]*>([^<]+)<", t, re.S); print("OUT dates", n, m[1][:200] if m else None)
def get(layer, d, box, w, h, f="image/jpeg"): r = requests.get(U, params=dict(SERVICE="WMS", REQUEST="GetMap", VERSION="1.1.1", LAYERS=layer, STYLES="", SRS="EPSG:4326", BBOX=",".join(map(str, box)), WIDTH=w, HEIGHT=h, FORMAT=f, TIME=f"{d:%Y-%m-%d}", TRANSPARENT="TRUE" if "png" in f else "FALSE"), timeout=180); return r  # noqa: E302, E704
for d in ("2021-08-05", "2024-06-10", "2026-10-04"):
    a = time.time(); r = get("VIIRS_NOAA20_CorrectedReflectance_TrueColor", pd.Timestamp(d), (122, 24, 147, 46), 5000, 4400); x = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB")) if "jpeg" in r.headers.get("Content-Type", "") else None; print("OUT image", d, r.status_code, r.headers.get("Content-Type"), len(r.content), "%.1f s" % (time.time() - a), None if x is None else (x.shape, x.mean((0, 1)).round(1).tolist(), "black %.3f" % (x.max(2) == 0).mean()))
for l in [n for n in N if "rbit" in n and re.search("NOAA.?2[01]", n)][:6]:
    for d in ("2021-06-02", "2022-06-05", "2024-06-10", "2025-06-13", "2026-06-16", "2026-10-06"):                                                                                                  # multiples of 16 days before 2026-10-06
        k = (pd.Timestamp("2026-10-06") - pd.Timestamp(d)).days % 16; r = get(l, pd.Timestamp(d), (110, 34.5, 160, 35.5), 5000, 100, "image/png")
        try: x = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGBA"))[..., 3]; c = np.flatnonzero((x > 128).sum(0) >= 1); g = np.split(c, np.flatnonzero(np.diff(c) > 30) + 1) if len(c) else []; print("OUT track", l, d, "phase", k, [round(110 + float(v.mean()) / 100, 2) for v in g][:8])
        except Exception as e: print("OUT track", l, d, r.status_code, type(e).__name__, r.text[:80])  # noqa: BLE001
