"""Choice of the rule against VIIRS of 2023 only: hard line, ramp, or a table of the VIIRS low fraction by anomaly (docs/PREDAWN_PLAN.md)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates as mc
sys.path.insert(0, str(Path(__file__).resolve().parent))
import night_map as nm, predawn_dev as pv
QD, QT = (0.0001, -0.0070, 0.0620), (-6.1699, 0.0242, -0.0784)            # clear-sky curves of predawn_dev (run 52285735111)
AE, CE = np.arange(-8, 6.01, .25), np.arange(-16, 6.01, 1.)
cur = lambda q, s: q[0] + q[1] * s + q[2] * s * s / 100  # noqa: E731


def table(A, C, y):
    """Mean VIIRS low fraction on a grid of A (0.25 K) and C (1 K), smoothed by one bin."""
    a, c = np.clip(A, AE[0], AE[-1] - 1e-3), np.clip(C, CE[0], CE[-1] - 1e-3); n = np.histogram2d(a, c, [AE, CE])[0]; s = np.histogram2d(a, c, [AE, CE], weights=y)[0]; g = lambda x: gaussian_filter(x, 1, mode="nearest"); return (g(s) + .5 * gaussian_filter(s, 4, mode="nearest") / np.maximum(gaussian_filter(n, 4, mode="nearest"), 1e-9)) / (g(n) + .5)  # noqa: E731


def look(T, A, C):
    """Value of the table at the anomalies (bilinear, edges held)."""
    i, j = (np.clip(A, AE[0], AE[-1]) - AE[0]) / .25 - .5, (np.clip(C, CE[0], CE[-1]) - CE[0]) / 1. - .5; return mc(T, [np.clip(i, 0, T.shape[0] - 1), np.clip(j, 0, T.shape[1] - 1)], order=1).astype(np.float32)


def matched(g):
    """All 2 km pixels seen by both instruments within 20 minutes of 01:40 in 2023, with the anomalies."""
    V = pv.viirs(g); D, X4, XA, S, v, d = pv.raw("0140", g); ix = {x: i for i, x in enumerate(d)}; A = np.where(v, D - cur(QD, S), np.nan).astype(np.float32); C = np.where(v, XA - cur(QT, S), np.nan).astype(np.float32); mon = np.array([int(x[4:6]) for x in d]); Ai, Ci = np.clip(np.round(np.nan_to_num(A, nan=-9) * 20), -127, 127).astype(np.int8), np.clip(np.round(np.nan_to_num(C, nan=-60) * 2), -127, 127).astype(np.int8); a0, c0 = nm.reference(Ai, Ci, v & (X4 > 0) & (abs(Ai.astype(np.int16)) < 50) & (Ci > -16), mon); R = []
    for (x, s), a in V.items(): i = ix[x]; w = np.flatnonzero((a[0] >= .8 * g["n"]) & (g["n"] >= 12) & v[i]); m = mon[i] - 5; R.append(pd.DataFrame(dict(p=w.astype(np.int32), m=np.int8(m), dd=np.int16(i), vis=(a[1][w] / a[0][w]).astype(np.float32), low=(a[2][w] / np.maximum(a[1][w], 1)).astype(np.float32), X4=X4[i, w], A=A[i, w] - a0[m, w] / 20, C=C[i, w] - c0[m, w] / 2)))
    return pd.concat(R, ignore_index=True).dropna(subset=["A", "C"])


def main():
    g = pv.geometry(); R = matched(g); hid = R.X4 < 0; print("OUT looks", len(R), "| hidden: Himawari %.3f VIIRS %.3f, agreement %.3f" % (hid.mean(), 1 - R.vis.mean(), (hid == (R.vis < .5)).mean())); w = R[(R.vis >= .8) & ~hid]; A, C, y = (w[c].to_numpy() for c in ("A", "C", "low")); half = (w.dd.to_numpy() // 5) % 2 == 0; z = g["z"][w.p]; n = np.bincount(w.p, minlength=len(g["z"])); keep = n >= 25
    zb = np.digitize(z, [200, 600, 1000]); key = (np.floor(g["la"][w.p]).astype(int) * 1000 + np.floor(g["lo"][w.p]).astype(int)) * 100 + zb * 10 + w.m.to_numpy(); u, ki = np.unique(key, return_inverse=True); kn = np.bincount(ki); big = kn >= 400; zq = pd.cut(pd.Series(g["z"]), [-1, 200, 400, 600, 800, 1000, 1250, 1500, 2000, 4000]).cat.codes.to_numpy(); hill = z >= 400
    def line(name, L, sel=None):
        L = np.asarray(L, np.float32); s = np.ones(len(L), bool) if sel is None else sel; f = [np.bincount(w.p.to_numpy()[s], x[s], len(n)) / np.maximum(np.bincount(w.p.to_numpy()[s], minlength=len(n)), 1) for x in (L, y)]; k = np.bincount(w.p.to_numpy()[s], minlength=len(n)) >= (25 if sel is None else 12); r = [x[k] - (np.bincount(zq[k], x[k], 9) / np.maximum(np.bincount(zq[k], minlength=9), 1))[zq[k]] for x in f]; b = np.bincount(ki[s], minlength=len(u)) >= 200; c = [np.bincount(ki[s], x[s], len(u))[b] / np.bincount(ki[s], minlength=len(u))[b] for x in (L, y)]; q = np.polyfit(c[0], c[1], 1); e = c[1] - c[0]
        print("OUT %-34s| share %.3f (%.3f), hills %.3f (%.3f) | looks r %.3f rmse %.3f, value when VIIRS >0.9: %.2f, <0.1: %.3f | pixels at equal elevation r %.3f, sd ratio %.2f | cell x month x elevation (%d): r %.3f, VIIRS = %.3f + %.2f x, mean |diff| %.3f" % (name, L[s].mean(), y[s].mean(), L[s & hill].mean(), y[s & hill].mean(), np.corrcoef(L[s], y[s])[0, 1], np.sqrt(((L[s] - y[s]) ** 2).mean()), L[s & (y > .9)].mean(), L[s & (y < .1)].mean(), np.corrcoef(*r)[0, 1], r[1].std() / r[0].std(), b.sum(), np.corrcoef(*c)[0, 1], q[1], q[0], abs(e).mean()), flush=True)
    for a, c in ((-1.2, -60), (-1.5, -6), (-1.3, -8)): line(f"line A<{a} or C<{c}", (A < a) | ((C < c) & (A < 2)))
    ramp = lambda a0, a1, c0, c1: np.maximum(np.clip((a0 - A) / (a0 - a1), 0, 1), np.where(A < 2, np.clip((c0 - C) / (c0 - c1), 0, 1), 0))  # noqa: E731
    for p in ((-.3, -2, -4, -8), (-.4, -2.4, -5, -10), (-.5, -2.5, -5, -10), (-.5, -3, -5, -10), (-.6, -2.2, -6, -10)): line(f"ramp {p}", ramp(*p))
    T = table(A, C, y); line("table, all nights", look(T, A, C)); T1 = table(A[half], C[half], y[half]); line("table of one half, other half", look(T1, A, C), ~half); T2 = table(A[~half], C[~half], y[~half]); line("the reverse", look(T2, A, C), half); line("ramp (-.5,-2.5,-5,-10), other half", ramp(-.5, -2.5, -5, -10), ~half)
    for m in range(6): k = w.m.to_numpy() == m; L = look(T, A, C); print("OUT month", m + 5, "table %.3f VIIRS %.3f; hills %.3f %.3f" % (L[k].mean(), y[k].mean(), L[k & hill].mean(), y[k & hill].mean()))
    print("OUT table (rows A from -8 by 0.25, every second; columns C from -16 by 1, every second)\nOUT " + pd.DataFrame(T[::2, ::2], index=(AE[:-1] + .125)[::2], columns=(CE[:-1] + .5)[::2]).round(2).to_string().replace("\n", "\nOUT ")); Path("rule").mkdir(exist_ok=True); np.save("rule/table.npy", T.astype(np.float32)); json.dump(dict(QD=QD, QT=QT, A=[float(AE[0]), .25], C=[float(CE[0]), 1.], hidden_offset_K=0, table=np.round(T, 3).tolist()), open("rule/rule.json", "w"))
    f = Path("res"); f.mkdir(exist_ok=True); json.dump(dict(QD=QD, QT=QT, A0=float(AE[0]), dA=.25, C0=float(CE[0]), dC=1., hidden_offset_K=0, table=np.round(T.astype(float), 3).tolist()), open("res/rule.json", "w"))


if __name__ == "__main__": main()
