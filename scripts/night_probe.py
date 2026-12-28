"""What is available for a night-time low-cloud map: VIIRS I-band radiances (375 m) on NOAA Open Data, observers' reports at night."""
import io, re, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
sys.path.insert(0, str(Path(__file__).resolve().parent))
B = {"npp": "noaa-nesdis-snpp-pds", "j01": "noaa-nesdis-n20-pds", "j02": "noaa-nesdis-n21-pds"}


def q(b, p, d="/", n=1000):
    r = requests.get(f"https://{b}.s3.amazonaws.com/", params={"list-type": 2, "prefix": p, "delimiter": d, "max-keys": n}, timeout=60).text; return re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", r), [(k, int(s)) for k, s in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", r)]


for s, b in B.items():
    P = q(b, "")[0]; print("OUT", s, "products", len(P), [x for x in P if re.search(r"I[45]-SDR|IMG-GEO|DNB|JRR|I0[45]", x)])
    for p in P:
        if not re.search(r"I4-SDR|I5-SDR|IMG-GEO|JRR-Cloud", p): continue
        Y = q(b, p)[0]; M = {y[-5:-1]: [m[-3:-1] for m in q(b, y)[0]] for y in Y}; print("OUT", s, p, {y: (m[0] + "-" + m[-1] + f" ({len(m)})") if m else "" for y, m in M.items()}, flush=True)
for s, b in B.items():
    for p in ("VIIRS-I4-SDR", "VIIRS-I5-SDR", "VIIRS-IMG-GEO-TC", "VIIRS-IMG-GEO"):
        for d in ("2023/08/10", "2024/08/10", "2026/08/10"):
            K = [k for h in ("15", "16", "17") for k in q(b, f"{p}/{d}/", "")[1] if re.search(r"_t" + h, k[0])] if False else [k for k in q(b, f"{p}/{d}/", "")[1]]
            print("OUT", s, p, d, "first 1000 keys", len(K), "mean MB %.1f" % (np.mean([x[1] for x in K]) / 1e6 if K else np.nan), K[0][0].split("/")[-1] if K else "", flush=True)
