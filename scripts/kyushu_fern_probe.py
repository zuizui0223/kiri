"""How many fern records of Kyushu in GBIF have a position good enough for 100-500 m maps? Counts by data set only, no coordinates."""
import time, requests
def get(p, **k):
    for i in range(8):
        time.sleep(.4)
        try: r = requests.get("https://api.gbif.org/v1/" + p, params=k, timeout=120)
        except Exception: time.sleep(10); continue
        if r.ok: return r.json()
        time.sleep(15 * (i + 1))
    return {}
A = {"九州本土と屋久島・種子島": "POLYGON((129 30.1,132.2 30.1,132.2 34,129 34,129 30.1))"}; T = [("Polypodiopsida", "CLASS"), ("Hymenophyllaceae", "FAMILY"), ("Lycopodiopsida", "CLASS")]
for an, g in A.items():
    B = dict(country="JP", hasCoordinate="true", hasGeospatialIssue="false", geometry=g)
    for n, rk in T:
        k = get("species/match", name=n, rank=rk, kingdom="Plantae", strict="true").get("usageKey"); c = lambda **q: get("occurrence/search", taxonKey=k, limit=0, **B, **q).get("count")  # noqa: E731
        print("OUT", an, n, "all", c(), {f"<={u} m": c(coordinateUncertaintyInMeters=f"0,{u}") for u in (100, 250, 1000, 5000)}, "species", len(((get("occurrence/search", taxonKey=k, limit=0, facet="speciesKey", facetLimit=2000, **B).get("facets") or [{}])[0]).get("counts", [])), flush=True)
        if rk == "FAMILY": continue
        f = get("occurrence/search", taxonKey=k, limit=0, facet="datasetKey", facetLimit=12, **B).get("facets") or []
        for d in (f[0]["counts"] if f else []):
            r = get("occurrence/search", taxonKey=k, datasetKey=d["name"], limit=300, **B).get("results") or []; dec = lambda x: len(repr(x).split(".")[-1].rstrip("0")) if "." in repr(x) else 0  # noqa: E731
            u = [x.get("coordinateUncertaintyInMeters") for x in r]; m = sum(max(dec(x["decimalLatitude"]), dec(x["decimalLongitude"])) >= 4 for x in r) / max(len(r), 1); y = sorted(x["year"] for x in r if x.get("year")); s = sorted(v for v in u if v is not None); print("OUT  ", n, d["count"], (get("dataset/" + d["name"]).get("title") or "")[:70], "| sample", len(r), "stated %.2f" % (len(s) / max(len(r), 1)), "median", s[len(s) // 2] if s else None, "four decimals or more %.2f" % m, "years", (y[0], y[len(y) // 2], y[-1]) if y else None, flush=True)
