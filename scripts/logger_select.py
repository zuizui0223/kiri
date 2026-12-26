"""Choose the pairs by the rules fixed in docs/LOGGER_PAIRS_PLAN.md; prints them (not for Git)."""
import re, json, sys, time
import numpy as np, pandas as pd, requests
from scipy.spatial import cKDTree
KX = 111.32 * np.cos(np.radians(32.3)); KY = 111.0; C = pd.read_pickle("cand.pkl").reset_index(drop=True); PK = pd.read_csv("peaks.csv")
lay = C.park.map(lambda s: {m for m in re.findall(r" 1 (1[123]) ", " " + s + " ")}); C["zone"] = [3 if "13" in x else 2 if "12" in x else 1 if "11" in x else 0 for x in lay]; print("OUT zones", C.zone.value_counts().to_dict()); C = C[C.zone < 3].reset_index(drop=True)
X = np.stack([C.lat * KY, C.lon * KX], -1); P = cKDTree(X).query_pairs(10., output_type="ndarray"); d = np.hypot(*(X[P[:, 0]] - X[P[:, 1]]).T); P, d = P[d >= 2], d[d >= 2]; V = {k: C[k].to_numpy() for k in C if k not in ("park",)}; a, b = P.T; print("OUT pairs 2-10 km", len(P))
g = lambda k: V[k][a] - V[k][b]; sl = np.degrees(np.arctan(V["slope"])); mg = np.hypot(V["north"], V["east"]); cs = (V["north"][a] * V["north"][b] + V["east"][a] * V["east"][b]) / np.maximum(mg[a] * mg[b], 1e-6); ok = (abs(g("z")) <= 50) & (abs(sl[a] - sl[b]) <= 10) & (abs(g("tpi500")) <= 40) & (abs(g("tpi2500")) <= (80 if sys.argv[1] == "A" else 1e9)) & ((cs >= np.cos(np.pi / 4)) | ((mg[a] < .1) & (mg[b] < .1))); a, b, d = a[ok], b[ok], d[ok]; print("OUT matched pairs", len(a))  # noqa: E731
D5, D1, HA, HB = (g(k) for k in ("D_warm", "d100", "D_halfA", "D_halfB")); s = np.sign(D5); m5, m1, mh = abs(D5), D1 * s, np.minimum(HA * s, HB * s); sc = np.minimum(m5, m1); print("OUT 500 m difference quantiles (points)", (100 * np.quantile(m5, [.5, .9, .99, .999, 1])).round(2), "both maps", (100 * np.quantile(sc, [.5, .9, .99, .999, 1])).round(2))
for lo_, hi_ in ((2, 3), (3, 5), (5, 7), (7, 10)): w = (d >= lo_) & (d < hi_); print("OUT km", lo_, hi_, "pairs", int(w.sum()), "99.9% and max of the smaller difference", (100 * np.quantile(sc[w], [.99, .999, 1])).round(1), "at 5 points", int(((sc >= .05) & (mh >= .03) & w).sum()), "at 4", int(((sc >= .04) & (mh >= .02) & w).sum()))
for T in (.06, .05, .04):
    k = np.flatnonzero((sc >= T) & (mh >= T - .02)); k = k[np.argsort(-sc[k])]; S = []; cen = (X[a] + X[b]) / 2
    for i in k:
        if all(np.hypot(*(cen[i] - cen[j])) >= 12 for j in S): S.append(i)
    print("OUT threshold", T, "pairs", len(k), "spaced", len(S), flush=True)
    if len(S) >= 10: break
def geo(la, lo):
    try: r = requests.get("https://mreversegeocoder.gsi.go.jp/reverse-geocoder/LonLatToAddress", params=dict(lat=la, lon=lo), timeout=30).json().get("results", {}); time.sleep(1); return r.get("muniCd", ""), r.get("lv01Nm", "")
    except Exception as e: print("OUT geo", type(e).__name__); return "", ""  # noqa: BLE001
try: MU = {m[0].zfill(5): m[1] for m in re.findall(r'MUNI_ARRAY\["(\d+)"\] = \'\d+,[^,]*,\d+,([^\']+)\'', requests.get("https://maps.gsi.go.jp/js/muni.js", timeout=30).content.decode("utf-8"))}
except Exception: MU = {}  # noqa: BLE001
for n, i in enumerate(S[:30]):
    hi, lo = (a[i], b[i]) if s[i] > 0 else (b[i], a[i]); o = dict(set=sys.argv[1], n=n + 1, T=T, km=round(float(d[i]), 1), diff500=round(100 * m5[i], 1), diff100=round(100 * m1[i], 1), half=round(100 * mh[i], 1), am=round(100 * (V["D_warm_0800"][hi] - V["D_warm_0800"][lo]), 1), noon=round(100 * (V["D_warm_1200"][hi] - V["D_warm_1200"][lo]), 1), pm=round(100 * (V["D_warm_1500"][hi] - V["D_warm_1500"][lo]), 1))
    for t, k in (("H", hi), ("L", lo)):
        r = C.loc[k]; q = np.hypot((PK.lat - r.lat) * KY, (PK.lon - r.lon) * KX); j = int(q.idxmin()); mu, nm = geo(r.lat, r.lon); o.update({t: dict(lat=round(float(r.lat), 4), lon=round(float(r.lon), 4), z=int(round(r.z)), slope=round(float(np.degrees(np.arctan(r.slope)))), asp=round(float(np.degrees(np.arctan2(r.east, r.north)) % 360)), tpi=round(float(r.tpi500)), tpi25=round(float(r.tpi2500)), tree=round(float(r.tree), 2), F=round(100 * float(r.F_warm), 1), c100=round(100 * float(r.c100), 1), road=round(float(min(r.road, 9999))), foot=round(float(min(r.foot, 9999))), zone=int(r.zone), peak=PK.name[j], pk=round(float(q[j]), 1), muni=MU.get(str(mu).zfill(5), str(mu)), place=nm)})
    print("ROW", json.dumps(o, ensure_ascii=False))
