"""Stage 34, after the result: recount the p values with other code, the power of the test, and what 'halve everywhere' gives (post hoc)."""
import pandas as pd, numpy as np, glob
D = pd.concat([pd.read_csv(f) for f in glob.glob("parts/**/part*.csv", recursive=True)]); D = D.round(10); R = D.query("tag=='real'").squeeze(); A = D.query("tag=='A'"); E = D.query("tag=='E'")
assert A.i.nunique() == 999 and len(A) == 999
for c in ("held_joint_bias", "held_lichen_bias", "held_fern_bias", "year_joint_bias"): print("OUT recount", c, "as good or better", int(A[c].le(R[c]).sum()), "of 999")
arms = ["fern_bias", "lichen_bias", "joint_nobias", "joint_bias"]; m = lambda d, h: d[[h + "_" + a for a in arms]].to_numpy(float).min(-1)
print("OUT recount best of four", int((m(A, "held") <= m(R.to_frame().T, "held")[0]).sum()), "year", int((m(A, "year") <= m(R.to_frame().T, "year")[0]).sum()))
fl = E.held_fern_bias.min(); a = A.held_joint_bias.to_numpy(); print("OUT floor %.3f; controls at the floor %d of 999" % (fl * 100, (a <= fl + 1e-9).sum())); pe = np.array([(1 + (a <= x + 1e-12).sum()) / 1000 for x in E.held_joint_bias]); print("OUT perfect plant: joint_bias p median %.3f, share with p<=0.05 %.2f" % (np.median(pe), (pe <= .05).mean()))
s = ["st_1991_2020_normals_lowvis_", "st_1991_2020_normals_near_saturated_lowvis_"]
for x in s: print("OUT stations", x, {k: round(float(R[x + k]) * 100, 2) for k in ("v12", "bias_only", "fern_bias", "lichen_bias", "joint_bias")})
B = pd.read_csv("rf48/predictions.csv"); W = pd.read_csv("rf50/coverage.csv"); W = W[W.panel.eq("known_40km_min3") & W.moisture.notna() & W.cyan.notna()]; B = B.merge(W[["region", "k"]], on=["region", "k"]); assert len(B) == 213
for f in (1, .8, .7, .6, .5): print("OUT v1.2 times", f, "mean of five %.2f" % (B.assign(e=(B.v12 * f - B.y).abs()).groupby("region").e.mean().mean() * 100), B.assign(e=(B.v12 * f - B.y).abs()).groupby("region").e.mean().mul(100).round(2).to_dict())
print("OUT observed and v1.2 by region", B.groupby("region")[["y", "v12"]].mean().mul(100).round(1).to_dict("index"))
