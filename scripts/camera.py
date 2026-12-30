"""Low-cloud classes on the summits seen by the mountain cameras of Kyushu (docs/CAMERA_PLAN.md). prep | extract HOUR(UTC) | score"""
import os, sys, glob, json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
# named summits (ordinary geography, not camera positions)
SUM = {"九重山": [(33.0936, 131.2342), (33.105, 131.2444)], "阿蘇・高岳": [(32.8844, 131.1039)], "阿蘇・杵島岳と烏帽子岳": [(32.889, 131.056), (32.874, 131.070)], "雲仙・平成新山": [(32.7614, 130.2989)], "新燃岳": [(31.9094, 130.8864)], "韓国岳": [(31.9342, 130.8617)], "高千穂峰": [(31.8864, 130.9189)], "桜島": [(31.5925, 130.6567)], "薩摩硫黄島": [(30.7931, 130.3053)], "口永良部島": [(30.4433, 130.2172)], "中之島": [(29.8592, 129.8569)], "諏訪之瀬島": [(29.6383, 129.7139)], "伽藍岳": [(33.3175, 131.4269)]}
LOW = {"草千里": (32.885, 131.052), "えびの高原": (31.945, 130.853), "雲仙・野岳": (32.739, 130.282)}                       # lower places, described only
CAM = {"九重山": ([50201, 50202, 50203], [50202]), "阿蘇・高岳": ([50301], []), "阿蘇・杵島岳と烏帽子岳": ([50302], []), "雲仙・平成新山": ([50401, 50402], []), "新燃岳": ([50501], []), "韓国岳": ([50505], [50504]), "高千穂峰": ([50502, 50508], [50507]), "桜島": ([50601, 50602], []), "薩摩硫黄島": ([50801], []), "口永良部島": ([50901], []), "中之島": ([51001], [51002]), "諏訪之瀬島": ([51102], []), "伽藍岳": ([51301], [])}
D0, D1 = datetime(2026, 11, 15), datetime(2026, 12, 28)                    # first day for the clear-sky reference, last day; other days: CAM_D0, CAM_D1, CAM_FROM (YYYY-MM-DD)
if os.environ.get("CAM_D1"): D0, D1 = (datetime.fromisoformat(os.environ[k]) for k in ("CAM_D0", "CAM_D1"))
FROM = datetime.fromisoformat(os.environ.get("CAM_FROM", "2026-12-21")).replace(tzinfo=timezone.utc)


def prep():
    import slope_japan as sj
    q = np.load("p/px.npz"); Z = np.zeros((sj.NR, sj.NC), np.float32); Z[q["i"], q["j"]] = q["z"]; k = np.zeros_like(Z, bool)
    _, t = sj.demtile((30, 130)); a, b = int(round((sj.N - 31) / sj.D)), int(round((130 - sj.W) / sj.D)); add = np.zeros_like(Z); add[a:a + 200, b:b + 200] = t; la, lo = np.meshgrid(sj.latc(np.arange(sj.NR)), sj.lonc(np.arange(sj.NC)), indexing="ij")
    isl = (Z == 0) & (add > 0) & (abs(la - 30.79) < .06) & (abs(lo - 130.29) < .07); Z[isl] = add[isl]                               # Satsuma-Iojima is missing in the land mask of the product
    for L in [*SUM.values(), *([v] for v in LOW.values())]:
        for y, x in L: k |= (abs(la - y) < .2) & (abs(lo - x) < .23)
    i, j = np.nonzero(k & (Z > 0)); np.savez_compressed("p/px.npz", i=i.astype(np.int16), j=j.astype(np.int16), z=Z[i, j]); print("OUT pixels", len(i), "added island pixels", int(isl.sum()), "highest there", float(add[isl].max()))
    for n, L in SUM.items(): m = area(i, j, Z[i, j], L); print("OUT", n, "summit pixels", int(m.sum()), "elevation %.0f-%.0f m" % (Z[i, j][m].min(), Z[i, j][m].max()))


def area(i, j, z, L):
    """Pixels within 2 km of a summit and not more than 250 m below the highest of them."""
    import slope_japan as sj
    o = np.zeros(len(z), bool)
    for y, x in L: d = np.hypot((sj.latc(i) - y) * 111.2, (sj.lonc(j) - x) * 111.2 * np.cos(np.radians(y))) <= 2; o |= d & (z >= z[d].max() - 250)
    return o


def offs():
    """Mean image offsets of Himawari-9 in November to December by hour (measured for the product), read between the hours."""
    T = pd.read_csv(next(Path("geo").rglob("geo_offsets.csv"))); T = T[(T.sat == 9) & T.month.str[5:].isin(["11", "12"])].copy(); T["h"] = T.hour.map({23: -1, 1: 1.5, 3: 3, 6: 6}); g = T.groupby("h")[["drow", "dcol"]].agg(["mean", "std"]); print("OUT offsets\n" + g.round(2).to_string()); return {h: tuple(float(np.interp(h, g.index, g[(c, "mean")])) / 4 for c in ("drow", "dcol")) for h in range(-1, 7)}


def extract(H):
    import sat_contact as sc, slope_japan as sj, slope_v1 as sv, slope_v12_full as v12, slope_v13 as v13, slope_v131 as v131
    from concurrent.futures import ThreadPoolExecutor
    q = np.load("p/px.npz"); G = v12.geo(); M = v13.Mover(G, q); r0, r1, c0, c1 = v13.window(G); off = offs()[H]; g = {**G, "R": G["R"] + off[0], "C": G["C"] + off[1]}; lim = np.maximum(4000, G["z"] + 2000); sc.H9 = sv.B[9]; A, A2, Hi, Ho, H8, T = [], [], [], [], [], []
    days = [D0 + timedelta(days=d) for d in range((D1 - D0).days + 1)]
    def one(d):
        t = d.replace(hour=H, tzinfo=timezone.utc); tmp = Path(f"tmp/{t:%m%d}"); tmp.mkdir(parents=True, exist_ok=True)
        for k in range(2):
            try:
                X = v12.load(t, g, tmp); p0, _, p2, high, _ = v12.place(X, g, sj.cosz(t, G["la"], G["lo"])); h, a, b = X[3], X[4], X[5]; W = np.zeros((r1 - r0, c1 - c0), np.uint8); v = np.where(np.isfinite(h) & (h > 0), np.clip(np.round(h / 50), 1, 255), 0).astype(np.uint8); y0, x0 = max(a, r0), max(b, c0); y1, x1 = min(a + h.shape[0], r1), min(b + h.shape[1], c1); W[y0 - r0:y1 - r0, x0 - c0:x1 - c0] = v[y0 - a:y1 - a, x0 - b:x1 - b]; return t, p0, p2, high, W
            except Exception as e: err = e  # noqa: BLE001
        print("OUT FAIL", t, type(err).__name__, str(err)[:120], flush=True); return None
    with ThreadPoolExecutor(2) as ex:
        for r in ex.map(one, days):
            if r is None: continue
            T.append(r[0]); A.append(r[1]); A2.append(r[2]); Ho.append(r[3]); H8.append(r[4]); Hi.append(v131.flag(r[4], g["R"] - r0, g["C"] - c0, lim)); print("TIME", r[0], flush=True)
    A, A2, Hi, Ho = (np.array(x) for x in (A, A2, Hi, Ho)); hod = np.full(len(T), H); mon = np.array([(t + timedelta(hours=9)).month for t in T]); al = np.ones(len(T), bool); y0, y2 = sj.classify(A, Hi, hod, mon, al), sj.classify(A2, Ho, hod, mon, al); Y = np.empty_like(y0)
    for n in range(len(T)): ix, _ = M.index(M.field(H8[n]), off, 0); Y[n] = M.apply(y0[n], np.where(y2[n] >= 2, y0[n], y2[n]), ix)
    b = A.astype(np.int16); s = np.sort(np.where(b >= 251, 255, b), 0); n_ = (s < 255).sum(0); clr = s[np.floor(.12 * np.maximum(n_ - 1, 0)).astype(int), np.arange(A.shape[1])]
    Path("cm").mkdir(exist_ok=True); np.savez_compressed(f"cm/cm_{H}.npz", t=np.array([t.isoformat() for t in T]), y=Y, a=A, clr=clr.astype(np.int16), h8=np.array(H8)); print("OUT hour", H, "times", len(T), "of", len(days), "low %.3f hidden %.3f snow %.3f unknown %.3f" % tuple(float((Y == c).mean()) for c in (1, 2, 3, 255)))
    R, C = np.round(g["R"]).astype(int) - r0, np.round(g["C"]).astype(int) - c0
    for name, L in {**SUM, **{"低い所：" + k: [v] for k, v in LOW.items()}}.items():
        if name.startswith("低"): d = np.hypot((sj.latc(q["i"]) - L[0][0]) * 111.2, (sj.lonc(q["j"]) - L[0][1]) * 94); m = d <= .8
        else: m = area(q["i"], q["j"], q["z"], L)
        o = {}
        for n, t in enumerate(T):
            if t < FROM: continue
            y = Y[n][m]; x = b[n][m]; e = (x - clr[m])[x < 251]; hh = H8[n][R[m], C[m]].astype(int) * 50; o[f"{t:%d}" if FROM.year == 2026 and D1 <= datetime(2026, 12, 28) else f"{t:%Y-%m-%d}"] = [*(int((y == c).sum()) for c in (0, 1, 2, 3, 255)), int(np.median(e)) if len(e) else -99, int(np.median(hh[hh > 0])) if (hh > 0).any() else 0, round(float((hh > 0).mean()), 2)]
        print("OUT J", json.dumps(dict(h=H, m=name, z=int(np.median(q["z"][m])), clr=int(np.median(clr[m])), low=round(float((Y[:, m] == 1).mean()), 3), hid=round(float((Y[:, m] == 2).mean()), 3), d=o), ensure_ascii=False))



def state(g):
    """Mountain state from the readings of one hour: 0 visible, 1 partly in cloud, 2 hidden, 9 unknown."""
    sc_, top = CAM[g.name[0]]; s = g[g.camera.isin(sc_) & (g.s < 9)]; c = g[g.camera.isin(top) & (g.c < 9)]; high = c[c.camera != 50507]
    if len(s):
        if (s.s == 0).any(): return 0
        if (s.s == 1).any(): return 1
        if (s.c != 1).any() or (c.c == 1).any(): return 2
        return 9
    return 9 if not len(high) else 2 if (high.c == 1).any() else 0


def table(gap=20, half=.5, lab="data/camera_labels_202612.csv", sat="data/camera_satellite_202612.json"):
    t = pd.read_csv(lab, parse_dates=["time_jst"]); t["hr"] = (t.time_jst + pd.Timedelta("30min")).dt.floor("h"); t["gap"] = (t.time_jst - t.hr).abs(); t = t[t.gap <= pd.Timedelta(minutes=gap)].sort_values("gap").drop_duplicates(["camera", "hr"]); S = json.load(open(sat)); R = []
    for m, (a, b) in CAM.items():
        x = t[t.camera.isin({*a, *b})].assign(m=m)
        if not len(x): continue
        for (n, h), g in x.groupby(["m", "hr"]):
            g.name = (n, h); st = state(g); v = S[m]["h"].get(str(h.hour), {}).get("d", {}).get(f"{h:%d}")
            if v is None: continue
            n0, n1, n2, n3, nx, ex, top, vt = v; N = n0 + n1 + n2 + n3
            if N == 0 or nx > N: continue
            R.append(dict(m=m, day=h.day, hour=h.hour, state=st, sat=2 if n2 >= half * N and n2 > 0 else 1 if n1 >= .5 * (N - n2) else 0, snow=n3 / N, low=n1 / N, hid=n2 / N, bright=ex, top=top, z=S[m]["z"], fog_only=st == 9))
    return pd.DataFrame(R)


def boot(x, f, n=5000, seed=0):
    r = np.random.default_rng(seed); d = np.unique(x.day); G = {k: g for k, g in x.groupby("day")}; v = [f(pd.concat([G[k] for k in r.choice(d, len(d))])) for _ in range(n)]; return tuple(np.nanquantile(v, [.025, .975]))


def score():
    T = table(); T.to_csv("res_table.csv", index=False) if Path("res").exists() else None; K = T[T.state < 9]; cov = lambda x: float((x.state > 0).mean()) if len(x) else np.nan  # noqa: E731
    print("OUT mountain-hours", len(T), "with a known state", len(K), "days", K.day.nunique()); print(pd.crosstab(T.sat.map({0: "clear", 1: "low", 2: "hidden"}), T.state).to_string())
    for c, n in ((1, "low cloud"), (0, "clear"), (2, "hidden")): x = K[K.sat == c]; print("OUT", n, "n", len(x), "share in cloud %.3f (%.3f to %.3f)" % (cov(x), *boot(x, cov)), "fully hidden %.3f" % (x.state == 2).mean())
    M = K.groupby("m").apply(lambda g: pd.Series(dict(n=len(g), z=g.z.iloc[0], cam=cov(g), low=(g.sat == 1).mean(), hid=(g.sat == 2).mean(), c_low=cov(g[g.sat == 1]), c_clear=cov(g[g.sat == 0]), c_hid=cov(g[g.sat == 2])))); S = json.load(open("data/camera_satellite_202612.json")); M["p"] = [((v[2] - v[0]) / v[1]) if (v := S[m]["v20"])[0] is not None else np.nan for m in M.index]; M["total"] = M.low + M.hid * M.p.fillna(M.p.mean()); print(M.round(3).to_string()); print("OUT mean difference %.3f, correlation %.2f" % ((M.total - M.cam).mean(), np.corrcoef(M.total, M.cam)[0, 1]))
    return T, M


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; {"prep": prep, "extract": lambda: extract(int(a[0])), "score": score}[c]()
