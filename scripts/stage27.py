"""A of docs/REALFOG27_PLAN.md: the piece of the high mountains of central Honshu (-0.50 in log-odds) at a mountain and in years that were not used to choose it."""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage25 as s5, realfog10 as r10


def piece():
    M = pd.read_pickle(s5.G1("r25/**/new.pkl")); Q = M[M.t0.dt.hour.isin([9, 12, 15])].copy(); Q["v12"] = s5.si(s5.lo(Q.v11) - .50); E = {}
    for k in ("v11", "v12"): T = r10.table(Q, k); T["error"] = (abs(T.topM - T.top) + abs(T.midM - T.mid)) / 2; E[k] = float(T.error.iloc[0]); print("OUT", k); print(T.round(2).to_string())
    a = pickle.load(open(s5.G1("r25/**/new_fit.pkl"), "rb"))["A"]; a = float(a[83]); f = lambda v: 100 * (v.v12.mean() - v.seen.mean()); c = s5.ci(Q, f); print("OUT A1", bool(E["v12"] < E["v11"] and E["v12"] <= 5), {k: round(v, 1) for k, v in E.items()}, "A2", bool(-.84 <= a <= -.16), "shift %.2f" % a, "| all bands with the piece: difference %.1f (95 %% %.1f to %.1f)" % (f(Q), *c)); Y = Q.assign(y=Q.t0.dt.year, hr=Q.t0.dt.hour)
    print("OUT by year"); print((100 * Y.groupby("y")[["seen", "v11", "v12"]].mean()).round(1).assign(n=Y.groupby("y").t.nunique()).to_string()); print("OUT by hour"); print((100 * Y.groupby("hr")[["seen", "v11", "v12"]].mean()).round(1).to_string()); print("OUT by month"); print((100 * Y.groupby(Y.t0.dt.month)[["seen", "v11", "v12"]].mean()).round(1).to_string()); print("OUT by band"); print((100 * Y.groupby("h")[["seen", "v11", "v12"]].mean()).round(1).to_string())


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
