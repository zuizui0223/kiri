"""How many Japanese GBIF records state a coordinate uncertainty small enough for 20-60 m layers?"""
import time, requests
def get(p, **k):
    for i in range(8):
        time.sleep(.4)
        try: r = requests.get("https://api.gbif.org/v1/" + p, params=k, timeout=120)
        except Exception: time.sleep(10); continue
        if r.ok: return r.json()
        time.sleep(15 * (i + 1))
    return {}
T = [("Hymenophyllaceae","FAMILY","Plantae"),("Polypodiopsida","CLASS","Plantae"),("Polypodiaceae","FAMILY","Plantae"),("Aspleniaceae","FAMILY","Plantae"),
     ("Davalliaceae","FAMILY","Plantae"),("Vittaria","GENUS","Plantae"),("Haplopteris","GENUS","Plantae"),("Phlegmariurus","GENUS","Plantae"),
     ("Meteoriaceae","FAMILY","Plantae"),("Bryophyta","PHYLUM","Plantae"),("Marchantiophyta","PHYLUM","Plantae"),
     ("Usnea","GENUS","Fungi"),("Parmeliaceae","FAMILY","Fungi"),("Lobariaceae","FAMILY","Fungi"),
     ("Stewartia pseudocamellia","SPECIES","Plantae"),("Stewartia monadelpha","SPECIES","Plantae"),("Stewartia serrata","SPECIES","Plantae"),("Tracheophyta","PHYLUM","Plantae")]
B = dict(country="JP", hasCoordinate="true", hasGeospatialIssue="false", limit=0)
for n, rk, kd in T:
    m = get("species/match", name=n, rank=rk, kingdom=kd, strict="true"); k = m.get("usageKey")
    if not k: print("ROW", n, "NOMATCH", m.get("matchType")); continue
    print("ROW", n, k, "all", get("occurrence/search", taxonKey=k, **B).get("count"),
          *[f"<={u}m {get('occurrence/search', taxonKey=k, coordinateUncertaintyInMeters=f'0,{u}', **B).get('count')}" for u in (30, 100, 250)], flush=True)
f = get("occurrence/search", taxonKey=7707728, coordinateUncertaintyInMeters="0,100", facet="datasetKey", facetLimit=6, **B).get("facets") or []
for c in (f[0]["counts"] if f else []): print("ROW dataset", c["count"], get("dataset/" + c["name"]).get("title"))
