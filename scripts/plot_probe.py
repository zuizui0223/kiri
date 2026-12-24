"""Are the national vegetation-survey plots on GBIF precise enough for 20 m layers? Aggregates only."""
import time, collections, requests
DS = {"veg2-5": "6b58525c-da6e-4d0a-a3fd-457efa65984b", "veg6-7": "5e610094-df1e-4073-85cb-260091509e1e",
      "veg2-3common": "d1d4931c-ba3a-4ebe-9e64-0b544d0d3271", "forest45": "b471e8c8-237a-4444-b2ef-0d5ba1903ead"}
TX = {"hymeno": 2372, "natsu": 5528315, "hime": 5528333, "hiko": 5528305}
def get(p, **k):
    for i in range(6):
        time.sleep(.5)
        r = requests.get("https://api.gbif.org/v1/" + p, params=k, timeout=120)
        if r.status_code == 429: time.sleep(20 * (i + 1)); continue
        if not r.ok: print("HTTP", r.status_code, p); return {}
        return r.json()
    return {}
def cen(x, n): return abs((x * n) % 1 - .5) < .02
for n, k in DS.items():
    m = get("dataset/" + k)
    print("##", n, "|", m.get("title"), "|", m.get("type"), "|", m.get("license"))
    for s in (m.get("samplingDescription") or {}).get("methodSteps") or []: print("   step:", s[:500])
    print("  total", get("occurrence/search", datasetKey=k, limit=0).get("count"), {a: get("occurrence/search", datasetKey=k, taxonKey=t, limit=0).get("count") for a, t in TX.items()})
    for a, q in {"any": {}, **{a: {"taxonKey": t} for a, t in TX.items()}}.items():
        rs = [x for x in get("occurrence/search", datasetKey=k, limit=300, **q).get("results", []) if "decimalLatitude" in x]
        if not rs: continue
        c = [(x["decimalLatitude"], x["decimalLongitude"]) for x in rs]
        dec = collections.Counter(len(str(la).split(".")[-1]) for la, _ in c)
        print("  ", a, "n", len(c), "unique", len(set(c)), "10km-centre %.2f" % (sum(cen(p, 12) and cen(q2, 8) for p, q2 in c) / len(c)),
              "1km-centre %.2f" % (sum(cen(p, 120) and cen(q2, 80) for p, q2 in c) / len(c)), "decimals", dict(dec),
              "unc", collections.Counter(x.get("coordinateUncertaintyInMeters") for x in rs).most_common(3), "elev", sum("elevation" in x for x in rs),
              "event", sum("eventID" in x for x in rs), "years", collections.Counter(x.get("year") for x in rs).most_common(3))
for u in ("http://gis.biodic.go.jp/webgis/sc-006.html", "http://www.vegetation.biodic.go.jp/", "http://gis.biodic.go.jp/webgis/sc-025.html?kind=vg67"):
    try:
        r = requests.get(u, timeout=40); r.encoding = r.apparent_encoding
        import re
        print("SITE", u, r.status_code, r.url, re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.text))[:700])
        print("  LINKS", [h for h in re.findall(r'href="([^"]+)"', r.text)][:60])
    except Exception as e: print("SITE_FAIL", u, type(e).__name__)
