"""Stage 34, second test (docs/REALFOG34_PLAN.md): do mountains with more filmy ferns or moister lichens than expected have more fog than the map v1.1?"""
import sys, json, re, sqlite3; sys.path[:0] = ["rfs"]
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from pyproj import CRS, Transformer
import stage32 as s3, cloudline as cl, rf37_fern_traits as atlas
from rf52_targeted_lichen import pull, FIELDS
src = open("rfs/rf56.py").read(); exec(src[src.index("def phot("):src.index("B=pd.read_csv('rf48/predictions.csv')")])  # phot, traits of RF56
O = Path("s34b"); O.mkdir(exist_ok=True); N = 999
H = {"Yakushima": -.69, "Kirishima": .01, "Kuju": -.21, "Hotaka": -.33, "Hiuchi": -.44, "Hiuchigatake": -.55, "Tateyama": 0., "Daisen": .27, "Aso": 0., "KARUIZAWA": .13, "NIKKO": -.07, "IBUKIYAMA": .5, "UNZENDAKE": -.49, "TSURUGISAN": .19, "Kawaguchiko": -.89, "Matsumoto": .93, "Suwa": -.19, "Oyama": -.15, "Rokko": .27, "Yashima": .63, "Sugadaira": -.23, "Akagi": -.86}  # run 53273708058
COV = ['z','zsd','mountain_fraction','tas_jja','tas_djf','pr_jja','pr_djf','sea','relief','north1','east1','tpi2','d_modis','survey_log','annual','dry_annual','warm_minus_cold','warm_night_minus_day']
NU = ['tas_jja','tas_djf','pr_jja','pr_djf','sea','zsd','mountain_fraction','record_log','dataset_log','matched_log']


def places():
    P = {}
    for n, nm in s3.CAMS.items(): a, d, _ = cl.VIEW[n]; y, x = cl.POS[n]; P.setdefault("Daisen" if nm in ("Karasugasen", "Daisenji", "Hiruzen") else nm, []).append((y + d * np.cos(np.deg2rad(a)) / 111200, x + d * np.sin(np.deg2rad(a)) / (111320 * np.cos(np.deg2rad(y)))))
    for v in json.load(open(s3.G1("o32/**/stations.json"))).values():
        for k in H:
            if k.isupper() and v["name"].upper().startswith(k): P[k] = [(v["lat"], v["lon"])]
    C = pd.read_csv("rf55/catalog.csv"); num = lambda t, k: float(eval(re.search(k + r"=([0-9+/.*()]+)", t)[1])); L = open("rfs/rf65.py").read().split("\n"); rk = next(l for l in L if "Rokko_2005" in l and "lat=" in l); ya = next(l for l in open("rfs/rf68.py") if "Yashima_9JST" in l and "lat=" in l); su = open("rfs/rf72b.py").read()  # noqa: E731
    for k, key in dict(Kawaguchiko="KAWAGU", Matsumoto="MATSU", Suwa="SUWA").items(): r = C[C.name.str.upper().str.startswith(key)].iloc[0]; P[k] = [(r.lat, r.lon)]
    for k, key in dict(Oyama="Tanzawa_Oyama", Akagi="Akagi").items(): r = C[C.site.eq(key)].iloc[0]; P[k] = [(r.lat, r.lon)]
    P["Rokko"] = [(num(rk, "lat"), num(rk, "lon"))]; P["Yashima"] = [(num(ya, "lat"), num(ya, "lon"))]; P["Sugadaira"] = [(num(su, "LAT"), num(su, "LON"))]; assert set(P) == set(H), set(P) ^ set(H); P["ASO"] = [next((v["lat"], v["lon"]) for v in json.load(open(s3.G1("o32/**/stations.json"))).values() if v["name"].upper().startswith("ASO"))]; return P


def rho(x, h): a, b = rankdata(x, axis=0), rankdata(h); a = a - a.mean(0); b = b - b.mean(); return (a.T @ b) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum())


def places_p(x, h, g, n=9999): r = rho(x, h); q = np.stack([g.permutation(len(h)) for _ in range(n)], 1); return float(r), (1 + int((rho(np.asarray(x)[q], h) >= r - 1e-12).sum())) / (n + 1)


def loo(x, h):
    e, e0 = [], []
    for i in range(len(h)): k = np.arange(len(h)) != i; b, a = np.polyfit(x[k], h[k], 1); e.append(h[i] - a - b * x[i]); e0.append(h[i] - h[k].mean())
    return float(np.sqrt(np.mean(np.square(e0)))), float(np.sqrt(np.mean(np.square(e))))


def verdict(tag, real, ctrl, h, g, names):
    r, pb = places_p(real, h, g); rc = rho(ctrl, h); pa = (1 + int((rc >= r - 1e-12).sum())) / (1 + len(rc)); a, b = loo(np.asarray(real), h); ok = pa <= .025 and pb <= .025
    print("OUT", tag, "mountains", len(h), "| rank correlation %.2f" % r, "| unrelated species: median %.2f, 97.5 %% %.2f, p %.3f" % (np.median(rc), np.quantile(rc, .975), pa), "| mountains swapped p %.3f" % pb, "|", "PASS" if ok else "FAIL", "| leave one out: others' mean %.3f, with plants %.3f (%.0f %%)" % (a, b, 100 * (b / a - 1)))
    bs = np.array([names[i] not in ("Kawaguchiko", "Matsumoto", "Suwa") for i in range(len(h))]); r2, p2 = places_p(np.asarray(real)[bs], h[bs], g); print("OUT   without the basins: %d mountains, %.2f, p %.3f" % (bs.sum(), r2, p2)); return dict(n=len(h), rho=r, p_species=pa, p_places=pb, ok=bool(ok), loo=[a, b], no_basin=[r2, p2])


def power(h, g, n=400):
    R = {}
    for t in (.7, .5):
        k = 0
        for _ in range(n): z = (h - h.mean()) / h.std(); x = t * z + np.sqrt(1 - t * t) * g.standard_normal(len(h)); k += places_p(x, h, g, 999)[1] <= .025
        R[t] = k / n
    return R


def main():
    g = np.random.default_rng(3410); raw, comm, tc = atlas.prepare(); E = raw[(raw.mountain_pixels >= 30) & (raw.abundance >= 50)].dropna(subset=list(dict.fromkeys(COV + NU[:7]))).reset_index(drop=True); con = sqlite3.connect("source/japan_ferns_shape_full.gpkg"); x0, y0 = con.execute("select min_x,min_y from gpkg_contents where data_type='features'").fetchone(); crs = CRS.from_wkt(con.execute("select definition from gpkg_spatial_ref_sys where srs_id=100000").fetchone()[0]); con.close(); tf, inv = Transformer.from_crs(4326, crs, always_xy=True), Transformer.from_crs(crs, 4326, always_xy=True)
    P = places(); K = {n: [int(atlas.grid_key(*tf.transform(lo, la), x0, y0)) for la, lo in v] for n, v in P.items() if n != "ASO"}; has = set(E.k); K = {n: [k for k in v if k in has] for n, v in K.items()}; print("OUT cells", len(E), "| mountains with a cell", sum(bool(v) for v in K.values()), "of 22 | without:", [n for n, v in K.items() if not v], flush=True)
    C = comm.loc[E.grids, tc.index].to_numpy(float); F = np.flatnonzero(tc.filmy.to_numpy() == 1); M = np.flatnonzero(tc.filmy.to_numpy() == 0); fr = np.log1p(C.sum(0)); S = [list(F)]
    for _ in range(N):
        pick = []
        for j in F: pool = np.setdiff1d(M, pick); pick.append(int(g.choice(pool[np.argsort(np.abs(fr[pool] - fr[j]), kind="stable")[:20]])))
        S.append(pick)
    Y = np.stack([np.log((C[:, s].sum(1) + .5) / (C.sum(1) - C[:, s].sum(1) + .5)) for s in S], 1); Z = np.zeros_like(Y)
    for b in E.block.unique(): tr = E.block.ne(b).to_numpy(); sc = StandardScaler().fit(E.loc[tr, COV]); X = sc.transform(E[COV]); m = Ridge(alpha=20).fit(X[tr], Y[tr]); sd = np.maximum((Y[tr] - m.predict(X[tr])).std(0), .1); Z[~tr] = np.clip((Y[~tr] - m.predict(X[~tr])) / sd, -3, 3)
    at = {int(k): i for i, k in enumerate(E.k)}; ms = [n for n in H if K[n]]; h = np.array([H[n] for n in ms]); V = np.stack([Z[[at[k] for k in K[n]]].mean(0) for n in ms]); old = pd.read_csv("rf67/atlas_eligible_features.csv").set_index("k").fern_filmy; print("OUT same value as RF67 (v1.2 fog), correlation over the cells %.3f" % np.corrcoef(Z[:, 0], old.reindex(E.k).fillna(0))[0, 1]); out = {}
    print("OUT power", {k: round(v, 2) for k, v in power(h, g).items()}); out["fern"] = verdict("Q1 ferns", V[:, 0], V[:, 1:], h, g, ms); T = pd.DataFrame(dict(mountain=ms, habit=h, fern=V[:, 0].round(2), species=[int(C[[at[k] for k in K[n]]][:, F].sum(1).mean()) for n in ms], specimens=[int(E.abundance[[at[k] for k in K[n]]].mean()) for n in ms]))
    t = traits(pd.read_csv("rf55/trait_table.csv")); rows, eff = [], []                          # lichens
    for k in sorted({k for v in K.values() for k in v}):
        r = E.iloc[at[k]]; bb = inv.transform_bounds(r.x - 40000, r.y - 40000, r.x + 40000, r.y + 40000, densify_pts=41); rec, _ = pull((bb[0] - .02, bb[1] - .02, bb[2] + .02, bb[3] + .02)); D = pd.DataFrame(rec, columns=FIELDS).drop_duplicates("key")
        for c in ("decimalLatitude", "decimalLongitude", "coordinateUncertaintyInMeters", "year"): D[c] = pd.to_numeric(D[c], errors="coerce")
        D = D[D.occurrenceStatus.isin(["PRESENT", "DETECTED"]) & D.datasetKey.notna() & D.coordinateUncertaintyInMeters.between(0, 20000) & D.year.between(1950, 2026)].copy(); alias = D.acceptedScientificName.fillna(D.scientificName).str.extract(r"^([A-Z][a-zA-Z-]+ [a-z][a-z-]+)\b")[0]; D["species"] = D.species.fillna(alias.where(D.taxonRank.isin(["SPECIES", "SUBSPECIES", "VARIETY", "FORM"]))).str.strip().str.replace(" ", "_", regex=False); D = D[D.species.notna()]
        xx, yy = tf.transform(D.decimalLongitude.to_numpy(), D.decimalLatitude.to_numpy()); D = D[np.hypot(xx - r.x, yy - r.y) + D.coordinateUncertaintyInMeters.to_numpy() <= 40000]; rows.append(pd.DataFrame(dict(species=D.species.unique())).assign(k=k)); eff.append(dict(k=k, records=len(D), datasets=D.datasetKey.nunique()))
    U = pd.concat(rows).merge(t[["species", "accepted_name", "moisture", "cyan"]], on="species").drop_duplicates(["k", "accepted_name"]); pool = U.drop_duplicates("accepted_name").sort_values("accepted_name").reset_index(drop=True); ix = {n: i for i, n in enumerate(pool.accepted_name)}; U["a"] = U.accepted_name.map(ix); n = U.groupby("k").size(); eff = pd.DataFrame(eff).set_index("k"); eff["matched"] = n.reindex(eff.index).fillna(0); good = eff.index[eff.matched >= 3]; G = E.set_index("k").loc[good]; G["record_log"], G["dataset_log"], G["matched_log"] = np.log1p(eff.records[good]), np.log1p(eff.datasets[good]), np.log1p(eff.matched[good])
    X = StandardScaler().fit_transform(G[NU]); inc = np.zeros((len(good), len(pool))); gi = {k: i for i, k in enumerate(good)}
    for k, a in zip(U.k, U.a):
        if k in gi: inc[gi[k], a] = 1
    inc /= inc.sum(1, keepdims=True); res = lambda v: (inc @ v) - Ridge(alpha=3).fit(X, inc @ v).predict(X)  # noqa: E731
    ml = [m for m in ms if any(k in gi for k in K[m])]; hl = np.array([H[m] for m in ml]); av = lambda R: np.stack([R[[gi[k] for k in K[m] if k in gi]].mean(0) for m in ml]); print("OUT lichens: cells", len(good), "species with traits", len(pool), "| mountains", len(ml), "| without:", [m for m in ms if m not in ml])  # noqa: E731
    if len(ml) >= 8:
        for c, tag in (("moisture", "Q2 lichens, moisture"), ("cyan", "   (description) lichens, cyanobacteria")): v = pool[c].to_numpy(float); A = res(np.stack([v] + [v[g.permutation(len(v))] for _ in range(N)], 1)); R = av(A); out["lichen_" + c] = verdict(tag, R[:, 0], R[:, 1:], hl, g, ml); T["lichen_" + c] = T.mountain.map(dict(zip(ml, R[:, 0].round(2))))
        print("OUT power for the lichens", {k: round(v, 2) for k, v in power(hl, g).items()})
    print("OUT " + T.sort_values("habit").to_string(index=False).replace("\n", "\nOUT ")); T.to_csv(O / "mountains.csv", index=False); json.dump(out, open(O / "result.json", "w"), indent=1)


if __name__ == "__main__": main()
