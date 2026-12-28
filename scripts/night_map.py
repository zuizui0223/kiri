"""Night-time low cloud on all land pixels with the rule fixed on 2023 (docs/NIGHT_PLAN.md). classes K | score | build OUT"""
import glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, night as nt, night_dev as nd, night_dev2 as d2
QD, QT = (-0.3548, 0.0258, 0.0576), (-3.9406, -0.0403, -0.0532); LOW, COLD, CIR = -1.0, -6., 2.
MONTHS = [f"{y}-{m:02d}" for y in (2023, 2024, 2025, 2026) for m in range(5, 11)]; SATS = ("j01", "j02", "npp"); MS = range(5, 11)
WINTER = os.environ.get("SEASON") == "cold"          # November to April, counted as months 5 to 10 so that all windows of one month before and after stay the same (docs/COLDSEASON_PLAN.md)
if WINTER: MONTHS = [f"{y}-{m:02d}" for y in (2023, 2024, 2025, 2026) for m in (1, 2, 3, 4, 11, 12) if "2023-10" < f"{y}-{m:02d}" < "2026-12"]
pm = (lambda m: 5 + (m - 11) % 12) if WINTER else (lambda m: m)
cur = lambda q, s: q[0] + q[1] * s + q[2] * s * s / 100  # noqa: E731


def hmed(H, lo, hi):
    """Median bin of the histograms H (pixels x bins) between bins lo and hi (inclusive), and the count."""
    c = np.concatenate([np.zeros((len(H), 1), np.int32), np.cumsum(H, 1, dtype=np.int32)], 1); a, b = (np.take_along_axis(c, np.clip(x, 0, H.shape[1])[:, None], 1)[:, 0] for x in (lo, hi + 1)); return (c[:, 1:] >= (a + (b - a) / 2)[:, None] - 1e-6).argmax(1), b - a


def reference(A, C, use, mon, need=40):
    """Clear-sky mode of A (0.05 K units) and the median C (0.5 K units) near it, by pixel for each month's season."""
    P = A.shape[1]; ar = np.arange(P); a0, c0 = np.full((6, P), np.nan, np.float32), np.full((6, P), np.nan, np.float32)
    for k, m in enumerate(MS):
        w = np.flatnonzero(abs(mon - m) <= 1); H = np.zeros((P, 50), np.uint16)                 # bins of 0.1 K from -2.5 to 2.5
        for i in w: b = (A[i].astype(np.int16) + 50) // 2; g = use[i] & (b >= 0) & (b < 50); H[ar[g], b[g]] += 1
        c = np.full(P, 25)
        for _ in range(4): md, n = hmed(H, c - 10, c + 9); c = np.where(n > 0, md, c)
        n = hmed(H, c - 10, c + 9)[1]; mode = c * 2 - 50 + 1; G = np.zeros((P, 33), np.uint16)      # mode in units of 0.05 K, centre of the bin
        for i in w: g = use[i] & (abs(A[i].astype(np.int16) - mode) < 14); b = np.clip(C[i].astype(np.int16) + 16, 0, 32); G[ar[g], b[g]] += 1
        x, _ = hmed(G, np.zeros(P, int), np.full(P, 32)); ok = n >= need; a0[k], c0[k] = np.where(ok, mode, np.nan), np.where(ok, x - 16, np.nan)
    return a0, c0


def classes(k):
    assert (LOW, COLD, CIR) == (-1.0, -6.0, 2.0)                       # the thresholds of V1.9, fixed on 2023
    q = np.load("p/px.npz"); ix = d2.CH[k]; P = len(ix); z = q["z"][ix]; zc = d2.coarse(q)[ix]; la, lo = sj.latc(q["i"][ix]), sj.lonc(q["j"][ix]); E = nd.Era(MONTHS); H4, fz = np.maximum(4000, z + 2000), np.exp(-(z - zc) / 2200); W = {}
    A, C, F, meta, R, PH = [], [], [], [], [], []
    for m in MONTHS:
        for s in SATS:
            f = glob.glob(f"nx/**/n{k}_{s}_{m}.npz", recursive=True)
            if not f: print("OUT missing", s, m); continue
            f = np.load(f[0]); D, T, V, K = (f[n] for n in "DTVK"); dd = f["d"].astype(str); ps = pd.read_csv(glob.glob(f"nx/**/pass_{s}_{m}.csv", recursive=True)[0], dtype={"day": str, "orbit": int, "first": str}); orb = {(a, b): (c, t.zfill(7)) for a, b, c, t in zip(ps.day, ps["pass"], ps.orbit, ps["first"])}; g = glob.glob(f"nb/**/b{k}_{s}_{m}.npz", recursive=True); pc = {} if not g else pd.read_csv(g[0].replace(f"/b{k}_", "/pass_").replace(".npz", ".csv"), dtype={"day": str}).groupby("day").phase.first().to_dict(); g = np.load(g[0]) if g else None; gd = {} if g is None else {x: n for n, x in enumerate(g["d"].astype(str))}; gR, gO = (None, None) if g is None else (g["R"], g["O"])
            for i, d in enumerate(dd):
                if d not in E.d: continue
                if d not in W: t4, w = E.at(d, la, lo, H4); ta, _ = E.at(d, la, lo, np.maximum(z, 0)); W = {d: (t4, ta, w * fz)} if len(W) > 2 else {**W, d: (t4, ta, w * fz)}
                t4, ta, w = W[d]; v = (V[i] <= 50) & (D[i] > -128) & np.isfinite(t4 + w); t5 = T[i] / 2. + 190; sw = w / np.cos(np.radians(np.minimum(V[i], 60))); a = D[i] / 10. - cur(QD, sw); c = t5 - ta - cur(QT, sw)
                A.append(np.where(v, np.clip(np.round(a * 20), -127, 127), -128).astype(np.int8)); C.append(np.where(v, np.clip(np.round(c * 2), -127, 127), -128).astype(np.int8)); F.append(np.where(v, (t5 < t4).astype(np.uint8), 255).astype(np.uint8)); r = np.full(P, 255, np.uint8)
                if d in gd:
                    o = np.array([orb.get((d, n), (-1, ""))[0] % 250 for n in range(4)]); r = np.where(gO[gd[d]] == o[np.clip(K[i], 0, 3)], gR[gd[d]], 255).astype(np.uint8)
                R.append(r); PH.append(float(pc.get(d, 999))); meta.append((d, s, min((orb[d, n][1] for n in range(4) if (d, n) in orb), default="")))
        print("OUT", m, "looks", len(A), flush=True)
    A, C, F, R = (np.array(x) for x in (A, C, F, R)); meta = pd.DataFrame(meta, columns=["d", "s", "t"]); mon = pm(meta.d.str[4:6].astype(int).to_numpy()); yr = meta.d.str[:4].astype(int).to_numpy(); val = F < 255
    use = val & (F == 0) & (abs(A.astype(np.int16)) < 50) & (C > -16); a0, c0 = reference(A, C, use, mon); Y = np.full(A.shape, 255, np.uint8)
    for n, m in enumerate(MS):
        for i in np.flatnonzero(mon == m): a, c = (A[i] - a0[n]) / 20, (C[i] - c0[n]) / 2; Y[i] = np.where(~val[i], 255, np.where(F[i] == 1, 2, np.where(np.isnan(a), 255, ((a < LOW) | ((c < COLD) & (a < CIR))))))
    del A, C, F
    # moonlight: the daytime rule, same pixel and season
    B = np.full(R.shape, 255, np.uint8); ref = np.full((6, P), np.nan, np.float32)
    for n, m in enumerate(MS):
        w = np.flatnonzero((abs(mon - m) <= 1) & (R < 255).any(1)); x = np.sort(R[w], 0); c = (x < 255).sum(0); r = x[np.floor(.12 * np.maximum(c - 1, 0)).astype(int), np.arange(P)].astype(np.int16); bad = (c < 25) | (r > 60); ref[n] = np.where(bad, np.nan, r)
        for i in np.flatnonzero((mon == m) & (R < 255).any(1)): B[i] = np.where((R[i] == 255) | bad, 255, (R[i] > r + 16) & (R[i] > 30))
    # a stricter version: only nights within 45 degrees of full moon, with their own dark reference (a weak moon lifts the dark level everywhere)
    PH = np.array(PH); Q = np.full(R.shape, 255, np.uint8); st = PH <= 45
    for n, m in enumerate(MS):
        w = np.flatnonzero((abs(mon - m) <= 1) & st & (R < 255).any(1)); x = np.sort(R[w], 0); c = (x < 255).sum(0); r = x[np.floor(.12 * np.maximum(c - 1, 0)).astype(int), np.arange(P)].astype(np.int16); bad = (c < 20) | (r > 60)
        for i in np.flatnonzero((mon == m) & st & (R < 255).any(1)): Q[i] = np.where((R[i] == 255) | bad, 255, (R[i] > r + 16) & (R[i] > 30))
    half = ((pd.to_datetime(meta.d) - pd.Timestamp("2020-08-01")).dt.days // 10 % 2).to_numpy().astype(bool); every = np.ones(len(meta), bool)
    def tab(sel): return np.stack([np.stack([(Y[sel & (mon == m)] == 1).sum(0), (Y[sel & (mon == m)] < 255).sum(0), (Y[sel & (mon == m)] == 2).sum(0)]) for m in MS]).astype(np.uint16)          # month x (low, all, hidden) x pixel
    o = dict(all=tab(every), A=tab(half), B=tab(~half), **{f"y{y}": tab(yr == y) for y in (2023, 2024, 2025, 2026)}, **{s: tab((meta.s == s).to_numpy()) for s in SATS}); both = (B < 255) & (Y < 2)
    for n, w in (("moon", yr >= 2024), ("moon2023", yr == 2023), ("moonA", (yr >= 2024) & half), ("moonB", (yr >= 2024) & ~half)): b = both[w]; o[n] = np.stack([b.sum(0), (b & (Y[w] == 1)).sum(0), (b & (B[w] == 1)).sum(0), (b & (Y[w] == 1) & (B[w] == 1)).sum(0)]).astype(np.uint16)
    both2 = (Q < 255) & (Y < 2)
    for n, w in (("full", yr >= 2024), ("fullall", yr > 0), ("fullA", half), ("fullB", ~half)): b = both2[w]; o[n] = np.stack([b.sum(0), (b & (Y[w] == 1)).sum(0), (b & (Q[w] == 1)).sum(0), (b & (Y[w] == 1) & (Q[w] == 1)).sum(0)]).astype(np.uint16)
    Path("st").mkdir(exist_ok=True); np.savez_compressed(f"st/n_{k}.npz", ix=ix, a0=a0, c0=c0, moonref=ref, **o); Path("yn").mkdir(exist_ok=True); np.savez_compressed(f"yn/yn{k}.npz", y=Y, d=meta.d.to_numpy().astype(str), s=meta.s.to_numpy().astype(str), t=meta.t.to_numpy().astype(str)); v = Y < 255; print("OUT chunk", k, "looks", len(meta), "seen %.2f low %.3f hidden %.3f" % (v.mean(), (Y == 1).sum() / v.sum(), (Y == 2).sum() / v.sum()), "no reference %.3f" % np.isnan(a0).mean(), "moonlit looks", int((B < 255).any(1).sum()))


if __name__ == "__main__": classes(int(sys.argv[2])) if sys.argv[1] == "classes" else __import__("night_score").__dict__[sys.argv[1]](*sys.argv[2:])
