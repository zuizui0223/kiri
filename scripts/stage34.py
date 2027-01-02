"""Stage 34: does the plant-based correction RF63 use plant information?  Species are swapped, all else is RF63.
Usage: stage34.py run <shard> <shards> | merge"""
import sys, json, itertools
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
O = Path("s34"); O.mkdir(exist_ok=True); N = 999; NE = 99
SRC = open("rfs/rf63.py").read(); CUT = "G=pd.read_csv('prep/grids.csv')"; assert SRC.count(CUT) == 1
exec(SRC.split(CUT)[0].replace("O=Path('rf63');O.mkdir(exist_ok=True)", ""))  # the functions and settings of RF63, unchanged
RF56 = open("rfs/rf56.py").read(); a = RF56.index("def phot("); b = RF56.index("B=pd.read_csv('rf48/predictions.csv')"); exec(RF56[a:b])  # phot, traits
COV = ['z','zsd','mountain_fraction','tas_jja','tas_djf','pr_jja','pr_djf','sea','relief','north1','east1','tpi2','d_modis','survey_log','annual','dry_annual','warm_minus_cold','warm_night_minus_day']
ARMS = list(SPECS); BIOARMS = [x for x in ARMS if x != "bias_only"]


def ferns():
    """RF44: residual of the log-odds richness, for the filmy ferns (column 0) and N control sets of equally common other ferns"""
    G = pd.read_csv("prep/grids.csv"); T = pd.read_csv("prep/traits.csv", index_col=0)
    C = pd.read_csv("source/japan_ferns_comm_full.csv").set_index("grids").loc[G.grids, T.index].to_numpy(float)
    F = np.flatnonzero(T.filmy.to_numpy() == 1); M = np.flatnonzero(T.filmy.to_numpy() == 0); fr = np.log1p(C.sum(0)); rng = np.random.default_rng(3401); S = [list(F)]
    for _ in range(N):
        pick = []
        for j in F:
            pool = np.setdiff1d(M, pick); pick.append(int(rng.choice(pool[np.argsort(np.abs(fr[pool] - fr[j]), kind="stable")[:20]])))
        S.append(pick)
    Y = np.stack([np.log((C[:, s].sum(1) + .5) / (C.sum(1) - C[:, s].sum(1) + .5)) for s in S], 1); Z = np.zeros_like(Y)
    for k in G.block.unique():
        tr = G.block.ne(k).to_numpy(); sc = StandardScaler().fit(G.loc[tr, COV]); X = sc.transform(G[COV]); m = Ridge(alpha=20).fit(X[tr], Y[tr]); sd = np.maximum((Y[tr] - m.predict(X[tr])).std(0), .1)
        Z[~tr] = np.clip((Y[~tr] - m.predict(X[~tr])) / sd, -3, 3)
    return dict(zip(G.k.astype(int), Z)), len(F), float(np.median(fr[F])), float(np.median([np.median(fr[s]) for s in S[1:]]))


def lichens():
    """species lists of the camera cells (RF52) and the station cells (RF55) with the traits RF50/RF56 used"""
    t = traits(pd.read_csv("rf49/italic_augmented_traits.csv")); d = pd.read_csv("rf49/camera_neighborhood_species.csv")
    c = d[d.tier.eq("known") & d.radius_km.eq(40)].merge(t[["species", "accepted_name", "moisture", "cyan"]], on="species", validate="m:1").drop_duplicates(["region", "k", "accepted_name"])
    t2 = traits(pd.read_csv("rf55/trait_table.csv")); e = pd.read_csv("rf55/lichen_counts.csv").merge(t2[["species", "accepted_name", "moisture", "cyan"]], on="species", validate="m:1").drop_duplicates(["k", "accepted_name"])
    pool = pd.concat([c, e])[["accepted_name", "moisture", "cyan"]].drop_duplicates("accepted_name").sort_values("accepted_name").reset_index(drop=True)
    return c, e, pool


def means(c, e, pool, perm=None):
    v = pool[["moisture", "cyan"]].to_numpy(); v = v if perm is None else v[perm]; ix = {n: i for i, n in enumerate(pool.accepted_name)}
    f = lambda d, by: pd.DataFrame(v[d.accepted_name.map(ix).to_numpy()], columns=["lichen_moisture", "lichen_cyan"]).assign(**{x: d[x].to_numpy() for x in by}).groupby(by).mean()
    return f(c, ["region", "k"]), f(e, ["k"])


def base():
    G = pd.read_csv("prep/grids.csv"); B = pd.read_csv("rf48/predictions.csv").merge(G[["k"] + ENV], on="k", validate="m:1"); B["fern_filmy"] = B.filmy
    W = pd.read_csv("rf50/coverage.csv"); W = W[W.panel.eq("known_40km_min3")].rename(columns={"moisture": "lichen_moisture", "cyan": "lichen_cyan"}).dropna(subset=["lichen_moisture", "lichen_cyan"]).copy()
    for a, b in [("record_log", "records"), ("dataset_log", "datasets"), ("matched_log", "matched_species")]: W[a] = np.log1p(W[b])
    B = B.merge(W[["region", "k", "matched_species", "lichen_moisture", "lichen_cyan", "record_log", "dataset_log", "matched_log"]], on=["region", "k"], validate="m:1"); assert len(B) == 213 and B.n.sum() == 30635
    A = pd.read_csv("camera/predictions.csv.gz").groupby(KEY[:-1] + ["year"]).agg(y=("seen", "mean"), v12=("v12", "mean"), n=("seen", "size")).reset_index()
    Y = B.drop(columns=["y", "v12", "n"]).merge(A, on=KEY[:-1], validate="1:m"); Y = Y[Y.n.ge(10)]
    C = pd.read_csv("rf56/frozen_offsets.csv"); P = pd.read_csv("rf57/external_frozen_months.csv"); Q = pd.read_csv("rf60/observed_vs_frozen.csv")
    return B, Y, C, P, Q


def held(V, yearly):
    R = []
    for keys, Q in V.groupby(["region", "year"] if yearly else ["region"], sort=True):
        D = V[~V.region.eq(keys[0]) & buffer(V, Q)]; D = D[~D.year.eq(keys[1])] if yearly else D; assert D.region.nunique() >= 3
        opt, _ = tune(D); v = raw(D, Q); R.append(dict(region=keys[0], v12=abs(Q.v12 - Q.y).mean(), **{a: abs(rel(Q.v12, v[a, al] * s) - Q.y).mean() for a, (al, s, _) in opt.items()}))
    return pd.DataFrame(R).groupby("region").mean()


def stations(B, C, P, Y60):
    H = {}
    for r in C[C.supported].itertuples():
        T = C[C.site.eq(r.site)].copy(); T["region"] = r.site; D = B[buffer(B, T)]; opt, _ = tune(D); v = raw(D, T); H[r.site] = {a: float(v[a, al][0] * s) for a, (al, s, _) in opt.items()}
    q = Y60.merge(P[["site", "month", "v12"]].rename(columns={"v12": "base"}), on=["site", "month"], validate="m:1"); R = []
    for a in ["v12"] + ARMS:
        d = np.array([H.get(s, {}).get(a, 0.) if a != "v12" else 0. for s in q.site]); p = np.array([float(rel(b, x)) for b, x in zip(q.base, d)]); R.append(pd.Series(abs(p - q.observed), name=a))
    return pd.concat([q[["panel", "endpoint", "site"]], *R], axis=1).groupby(["panel", "endpoint", "site"]).mean().groupby(["panel", "endpoint"]).mean()


def swap(D, fern=None, lich=None, by=("region", "k")):
    D = D.copy()
    if fern is not None: D["fern_filmy"] = D.k.map(fern).astype(float)
    if lich is not None: m = lich.reindex(pd.MultiIndex.from_frame(D[list(by)]) if len(by) > 1 else D[by[0]]); D[["lichen_moisture", "lichen_cyan"]] = m.to_numpy()
    return D


def one(tag, i, data, fern, lc, le, full=True):
    B, Y, C, P, Q = data; b = swap(B, fern, lc); h = held(b, False); z = dict(tag=tag, i=i, **{"held_" + k: v for k, v in h.mean().items()}, **{f"reg_{r}": h.loc[r, "joint_bias"] for r in h.index})
    if full:
        z |= {"year_" + k: v for k, v in held(swap(Y, fern, lc), True).mean().items()}; s = C.supported; c = C.copy(); c.loc[s] = swap(C[s], fern, le, ("k",)); e = stations(b, c, P, Q)
        z |= {f"st_{p}_{n}_{a}": e.loc[(p, n), a] for p, n in e.index for a in e.columns}
    return z


def run(sh, shs):
    data = base(); B, Y, C, P, Q = data; Z, nf, fa, fb = ferns(); c, e, pool = lichens(); R = []; f = lambda i: {k: v[i] for k, v in Z.items()}
    if sh == 0:
        lc, le = means(c, e, pool); b = swap(B, f(0), lc); s = C.supported; cc = swap(C[s], f(0), le, ("k",)); q = lambda x, y: float(np.abs(x.to_numpy(float) - y.to_numpy(float)).max()); K = ["fern_filmy", "lichen_moisture", "lichen_cyan"]
        print("OUT filmy ferns", nf, "median log count", round(fa, 2), "controls", round(fb, 2), "| lichen species", len(pool), "moisture sd", round(pool.moisture.std(), 2), "with cyanobacteria", int(pool.cyan.sum()), "| cells of the cameras", B.groupby(["region", "k"]).ngroups, "regions", B.region.nunique())
        print("OUT R0 plant values remade, largest difference: cameras", {k: round(q(b[k], B[k]), 7) for k in K}, "stations", {k: round(q(cc[k], C.loc[s, k]), 7) for k in K}, flush=True); assert max(q(b[k], B[k]) for k in K) < 1e-6 and max(q(cc[k], C.loc[s, k]) for k in K) < 1e-6
        r = one("real", 0, data, None, None, None); R.append(r); print("OUT real", {k: (round(v * 100, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        for k, v in dict(held_joint_bias=3.81, held_bias_only=6.33, held_fern_bias=5.35, held_lichen_bias=3.83, year_joint_bias=4.93, year_bias_only=6.64).items(): assert abs(r[k] * 100 - v) < .0101, (k, r[k])
        cells = B[["region", "k"]].drop_duplicates().reset_index(drop=True); v = B.drop_duplicates(["region", "k"])[K].to_numpy(); L = [p for p in itertools.permutations(range(len(cells))) if list(p) != list(range(len(cells)))]
        if len(L) > 999: g = np.random.default_rng(3404); L = [L[x] for x in g.choice(len(L), 999, False)]
        def place(i, p):
            m = pd.DataFrame(v[list(p)], columns=K, index=pd.MultiIndex.from_frame(cells)); b = B.copy(); b[K] = m.reindex(pd.MultiIndex.from_frame(b[["region", "k"]])).to_numpy(); return dict(tag="D", i=i, **{"held_" + k: x for k, x in held(b, False).mean().items()})
        R += Parallel(4)(delayed(place)(i, p) for i, p in enumerate(L)); print("OUT D", len(L), "swaps of", len(cells), "cells", flush=True)
        err = (B.y - B.v12).groupby(B.region).mean(); g = np.random.default_rng(3405)
        def oracle(i, perm): b = swap(B, None, means(c, e, pool, perm)[0]); b["fern_filmy"] = b.region.map(err); return dict(tag="E", i=i, **{"held_" + k: x for k, x in held(b, False).mean().items()})
        R += Parallel(4)(delayed(oracle)(i, g.permutation(len(pool))) for i in range(NE))
    G = np.random.default_rng(3402); perms = [G.permutation(len(pool)) for _ in range(N)]; J = [i for i in range(N) if i % shs == sh]
    def job(i):
        lc, le = means(c, e, pool, perms[i]); fe = f(i + 1); return [one("A", i, data, fe, lc, le), one("B", i, data, fe, None, None, False), one("C", i, data, None, lc, le, False)]
    for r in Parallel(4, verbose=1)(delayed(job)(i) for i in J): R += r
    pd.DataFrame(R).to_csv(O / f"part{sh}.csv", index=False)


def merge():
    D = pd.concat([pd.read_csv(f) for f in sorted(Path(".").glob("parts/**/part*.csv"))], ignore_index=True); D.to_csv(O / "all.csv", index=False); real = D[D.tag.eq("real")].iloc[0]; print("OUT rows", D.tag.value_counts().to_dict())
    p = lambda x, y: (1 + int((x <= y + 1e-12).sum())) / (1 + len(x)); q = lambda x: [round(float(v) * 100, 2) for v in np.quantile(x, [.025, .5, .975])]; out = {}
    for t in "ABCDE":
        d = D[D.tag.eq(t)]
        for c in [c for c in D.columns if c.startswith(("held_", "year_", "st_", "reg_"))]:
            x = d[c].dropna()
            if len(x) and c.split("_")[-1] != "v12" and "bias_only" not in c: out[t, c] = dict(real=round(real[c] * 100, 2), control=q(x), p=round(p(x, real[c]), 4), n=len(x))
    for (t, c), v in out.items():
        if c.startswith("reg_") or t != "A" and "joint_bias" not in c and "held" not in c: continue
        print("OUT", t, c, v)
    for c in [c for c in D.columns if c.startswith("reg_")]: print("OUT region", c[4:], out["A", c])
    A = D[D.tag.eq("A")]; best = lambda d, h: d[[f"{h}_{a}" for a in BIOARMS]].min(axis=1); b0 = min(real[f"held_{a}"] for a in BIOARMS); bb = best(A, "held"); by = min(real[f"year_{a}"] for a in BIOARMS)
    print("OUT uniform lowering: held", round(real.held_bias_only * 100, 2), "year", round(real.year_bias_only * 100, 2), "| v1.2", round(real.held_v12 * 100, 2), round(real.year_v12 * 100, 2)); print("OUT controls better than uniform lowering:", round(float((A.held_joint_bias < A.held_bias_only).mean()), 3))
    P1 = p(A.held_joint_bias, real.held_joint_bias); P2 = p(bb, b0); c = [c for c in D.columns if c.startswith("st_1991_2020") and c.endswith("_joint_bias")]; print("OUT P1", round(P1, 4), P1 <= .05); print("OUT P2 best of four: real", round(b0 * 100, 2), "controls", q(bb), "p", round(P2, 4), P2 <= .05, "| year", round(by * 100, 2), q(best(A, "year")), round(p(best(A, "year"), by), 4))
    for k in c: print("OUT P3", k, "real", round(real[k] * 100, 2), "uniform", round(real[k.replace("joint_bias", "bias_only")] * 100, 2), "p", round(p(A[k], real[k]), 4))
    json.dump({f"{t}|{c}": v for (t, c), v in out.items()} | dict(P1=P1, P2=P2), open(O / "summary.json", "w"), indent=1)


if __name__ == "__main__": run(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "run" else merge()
