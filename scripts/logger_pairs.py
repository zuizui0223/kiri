"""Pairs of forest slopes in Kyushu at the same height but with different low-cloud frequency (docs/LOGGER_PAIRS_PLAN.md). Coordinates go to the artifact and the log, not to Git."""
import sys, glob, io, json, re, time, zipfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, slope_v12_full as v12, fine100 as f, fine_japan as fj
W0, S0, E0, N0 = 129.5, 30.0, 132.5, 34.0
VOL = {"桜島": (31.577, 130.659, 5), "新燃岳": (31.909, 130.883, 4), "御鉢": (31.886, 130.910, 2), "えびの硫黄山": (31.947, 130.853, 2), "阿蘇中岳": (32.884, 131.085, 3), "平成新山": (32.761, 130.299, 2.5), "九重硫黄山": (33.096, 131.237, 1.5), "伽藍岳": (33.317, 131.427, 1.5), "鶴見岳": (33.286, 131.430, 1.5)}
KX = 111.32 * np.cos(np.radians(32.3)); KY = 111.0; xy = lambda la, lo: np.stack([np.asarray(la) * KY, np.asarray(lo) * KX], -1)  # noqa: E731


def osm(mask):
    """Points every ~25 m on roads and paths near high ground, and named peaks."""
    import osmium
    CAR = {"trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "service", "living_street", "track", "road"}; FOOT = {"path", "footway", "steps", "bridleway"}; P, K = {0: [], 1: []}, []
    for o in osmium.FileProcessor("kyushu.osm.pbf").with_locations():
        if o.is_node() and o.tags.get("natural") == "peak" and o.tags.get("name"): K.append((o.tags["name"], o.location.lat, o.location.lon))
        elif o.is_way() and (h := o.tags.get("highway")) in CAR | FOOT and o.tags.get("access") not in ("private", "no") and o.tags.get("tunnel") != "yes":
            c = np.array([(n.location.lat, n.location.lon) for n in o.nodes if n.location.valid()])
            if len(c) < 2: continue
            i, j = ((sj.N - c[:, 0]) / sj.D).astype(int), ((c[:, 1] - sj.W) / sj.D).astype(int); ok = (i >= 0) & (i < sj.NR) & (j >= 0) & (j < sj.NC)
            if not ok.any() or not mask[i[ok], j[ok]].any(): continue
            for a, b in zip(c[:-1], c[1:]): n = max(int(np.hypot(*((b - a) * [KY, KX])) / .025), 1); P[int(h in FOOT)].append(a + (b - a) * (np.arange(n) / n)[:, None])
    print("OUT osm points", {k: sum(map(len, v)) for k, v in P.items()}, "peaks", len(K), flush=True); return [np.concatenate(P[k]) for k in (0, 1)], pd.DataFrame(K, columns=["name", "lat", "lon"])


def parks():
    import geopandas as gpd, requests
    O = []
    for p in range(40, 47):
        for v in ("A10-15", "A10-10"):
            r = requests.get(f"https://nlftp.mlit.go.jp/ksj/gml/data/A10/{v}/{v}_{p}_GML.zip", timeout=300)
            if r.ok and r.content[:2] == b"PK": break
        else: print("OUT no park file", p, r.status_code, flush=True); continue
        z = zipfile.ZipFile(io.BytesIO(r.content)); d = Path(f"pk/{p}"); d.mkdir(parents=True, exist_ok=True); z.extractall(d)
        for s in d.rglob("*.shp"): g = gpd.read_file(s, encoding="cp932"); g = g.set_crs(4326, allow_override=True); g["src"] = v; O.append(g)
    G = pd.concat(O, ignore_index=True); print("OUT park columns", list(G.columns), "rows", len(G)); [print("OUT ", c, G[c].astype(str).value_counts().head(12).to_dict()) for c in G.columns if c != "geometry"]; return G


def main():
    from scipy.ndimage import uniform_filter as uf, maximum_filter as mx
    from scipy.spatial import cKDTree
    import rasterio as rio, geopandas as gpd
    from rasterio.windows import from_bounds
    q = np.load("p/px.npz"); z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; la, lo = sj.N - (np.arange(sj.NR) + .5) * sj.D, sj.W + (np.arange(sj.NC) + .5) * sj.D; box = (la[:, None] > S0) & (la[:, None] < N0) & (lo[None] > W0) & (lo[None] < E0); ky = box & ~((la[:, None] > 33.0) & (lo[None] > 132.05)); hill = ky & (z >= 200)
    K = ("warm", "halfA", "halfB", "warm_0800", "warm_1030", "warm_1200", "warm_1500"); L = v12.layers("st3", q, K)
    def m3(a): m = np.isfinite(a); w = uf(m.astype(float), 3); return np.where(m, uf(np.where(m, a, 0).astype(float), 3) / np.maximum(w, 1e-9), np.nan)
    DL = {k: m3(sj.local_diff(np.where(hill, L[k], np.nan).astype(np.float32), z, hill)) for k in K}; print("OUT sd of equal-elevation difference", {k: round(float(np.nanstd(v[hill & (z >= 400)])), 4) for k, v in DL.items()}, flush=True); high = mx((ky & (z >= 380)).astype(np.uint8), 3) > 0; (RD, FT), PK = osm(high); TR, TF = cKDTree(xy(*RD.T)), cKDTree(xy(*FT.T)); F1 = next(Path("fj").rglob("kiri_slope_cloud_v1_japan_100m.tif")); F2 = next(Path("fj").rglob("kiri_slope_cloud_v1_equal_elevation_difference_100m.tif")); R = []; PD = .03
    for a in np.arange(S0, N0, .5):
        for o in np.arange(W0, E0, .5):
            s = (la[:, None] >= a) & (la[:, None] < a + .5) & (lo[None] >= o) & (lo[None] < o + .5) & ky & (z >= 380)
            if s.sum() < 5: continue
            f.RG["x"] = ("x", round(o - PD, 3), round(a - PD, 3), round(o + .5 + PD, 3), round(a + .5 + PD, 3)); dz, mg = f.glo30("x"); g = f.terrain(dz, mg, a); fj.water.tree = None; fj.water("x"); tree = fj.water.tree; t3 = uf(tree, 3); H, Wd = g["z"].shape; n = round(a + .5 + PD, 3); w = round(o - PD, 3); cla, clo = n - (np.arange(H) + .5) * .001, w + (np.arange(Wd) + .5) * .001
            def rd(p, b, nod, c):
                with rio.open(p) as r: x = r.read(b, window=from_bounds(w, n - H * .001, w + Wd * .001, n, r.transform).round_offsets().round_lengths(), boundless=True, fill_value=nod).astype(np.float32); x[x == nod] = np.nan; return x[:H, :Wd] * c
            c1, d1 = rd(F1, 2, 65535, 1e-4), rd(F2, 2, -32768, 1e-4); m = np.isfinite(d1); d13 = np.where(m, uf(np.where(m, d1, 0), 3) / np.maximum(uf(m.astype(np.float32), 3), 1e-6), np.nan); ok = (g["z"] >= 400) & (tree >= .9) & (t3 >= .8) & (g["slope"] <= .6) & np.isfinite(c1 + d13) & (cla[:, None] >= a) & (cla[:, None] < a + .5) & (clo[None] >= o) & (clo[None] < o + .5); i, j = np.nonzero(ok)
            if not len(i): continue
            A, B = cla[i], clo[j]; p, r_ = ((sj.N - A) / sj.D).astype(int), ((B - sj.W) / sj.D).astype(int); X = xy(A, B); dr, dff = TR.query(X, distance_upper_bound=5)[0], TF.query(X, distance_upper_bound=5)[0]; D = pd.DataFrame(dict(lat=A, lon=B, p=p, r=r_, **{k: g[k][i, j] for k in ("z", "slope", "north", "east", "tpi500", "tpi2500")}, tree=tree[i, j], c100=c1[i, j], d100=d13[i, j], road=dr * 1000, foot=dff * 1000, **{"F_" + k: L[k][p, r_] for k in K}, **{"D_" + k: DL[k][p, r_] for k in K})); D = D[(np.minimum(D.road, D.foot) <= 300) & ky[p, r_] & np.isfinite(D.D_warm + D.D_halfA + D.D_halfB)]
            for nm, (va, vo, km) in VOL.items(): D = D[np.hypot((D.lat - va) * KY, (D.lon - vo) * KX) > km]
            D["acc"] = np.minimum(D.road, D.foot); R.append(D.sort_values("acc").drop_duplicates(["p", "r"])); print("OUT tile", a, o, "eligible", int(ok.sum()), "nodes", len(R[-1]), flush=True)
    C = pd.concat(R, ignore_index=True); G = parks(); pt = gpd.GeoDataFrame(C[["lat"]], geometry=gpd.points_from_xy(C.lon, C.lat), crs=4326); J = gpd.sjoin(pt, G, predicate="within"); cols = [c for c in G.columns if c not in ("geometry", "src")]; C["park"] = J.groupby(level=0).apply(lambda x: " / ".join(sorted({" ".join(str(v) for v in r if str(v) not in ("nan", "None")) for r in x[cols].itertuples(index=False)}))).reindex(C.index).fillna(""); C.to_pickle("cand.pkl"); print("OUT candidates", len(C), "in parks", int((C.park != "").sum())); [print("OUT park", n, k) for k, n in C.park.value_counts().head(30).items()]; PK.to_csv("peaks.csv", index=False)


if __name__ == "__main__": main()
