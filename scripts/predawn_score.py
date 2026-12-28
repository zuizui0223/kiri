"""Evening and before sunrise: classes of all nights with the fixed rule, and the three preset checks (docs/PREDAWN_PLAN.md). classes | score. Aggregates only."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates as mc, uniform_filter
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, night_dev as nd, night_map as nm, night_score as ns, predawn as pd_, predawn_dev as pv, predawn_rule as pr
SLOT = pv.SLOT; NAME = {"2100": "宵（21時）", "0140": "夜中（1時40分）", "0300": "3時", "pre": "夜明け前（日の出の1時間前）"}; KYB = ns.KYB


def classes():
    """Class of every night, 2 km pixel and time: 0-200 = low fraction x 200 where the scene is visible, 250 = hidden, 255 = no data."""
    r = json.load(open(Path(__file__).with_name("predawn_rule.json"))); T = np.array(r["table"], np.float32); assert tuple(r["QD"]) == pr.QD and tuple(r["QT"]) == pr.QT; g = pv.geometry(); o = {}
    for s in SLOT:
        D, X4, XA, S, v, d = pv.raw(s, g); mon = np.array([int(x[4:6]) for x in d]); m = mon - 5; A = np.where(v, D - pr.cur(pr.QD, S), np.nan).astype(np.float32); C = np.where(v, XA - pr.cur(pr.QT, S), np.nan).astype(np.float32); del D, XA, S; Ai, Ci = np.clip(np.round(np.nan_to_num(A, nan=-9) * 20), -127, 127).astype(np.int8), np.clip(np.round(np.nan_to_num(C, nan=-60) * 2), -127, 127).astype(np.int8); a0, c0 = nm.reference(Ai, Ci, v & (X4 > 0) & (abs(Ai.astype(np.int16)) < 50) & (Ci > -16), mon); A -= a0[m] / 20; C -= c0[m] / 2; bad = np.isnan(A + C); L = pr.look(T, np.nan_to_num(A), np.nan_to_num(C)); Y = np.where(~v, 255, np.where(X4 < 0, 250, np.where(bad, 255, np.round(np.clip(L, 0, 1) * 200)))).astype(np.uint8); w = Y < 255; hill = g["z"] >= 400; clr = (Y <= 200) & (abs(A) < .7)
        print("OUT", s, "nights", len(d), "seen %.3f" % w.mean(), "low %.3f hidden %.3f" % (np.where(Y <= 200, Y, 0)[w].sum() / 200 / w.sum(), (Y == 250).sum() / w.sum()), "| hills low %.3f" % (np.where(Y[:, hill] <= 200, Y[:, hill], 0).sum() / 200 / (Y[:, hill] < 255).sum()), "| no reference %.4f" % np.isnan(a0).mean(), "| reference A median by month", np.round(np.nanmedian(a0, 1) / 20, 2).tolist(), "C", np.round(np.nanmedian(c0, 1) / 2, 1).tolist(), "| spread of A near the reference: sd %.2f" % A[clr].std(), flush=True); o["Y" + s] = Y; o["a" + s], o["c" + s] = a0, c0
    pre = np.concatenate([np.load(glob.glob(f"ph/**/h_{m}.npz", recursive=True)[0])["pre"] for m in nm.MONTHS]); Path("pc").mkdir(exist_ok=True); np.savez_compressed("pc/classes.npz", d=d, pre=pre, **o); Y = o["Y0140"]; ix = {x: i for i, x in enumerate(d)}; R = []
    for y in ("2023", "2024", "2025", "2026"):                    # the fixed rule against VIIRS, also in the years not used for it
        V = pv.viirs(g, y); H, F, K, n, hh, hv = [], [], [], 0, [], []
        for (x, s), a in V.items(): i = ix[x]; w = (a[0] >= .8 * g["n"]) & (g["n"] >= 12) & (Y[i] < 255); hh.append((Y[i][w] == 250)); hv.append(1 - a[1][w] / a[0][w]); w &= (a[1] >= .8 * a[0]) & (Y[i] <= 200); H.append(Y[i][w] / 200.); F.append(a[2][w] / np.maximum(a[1][w], 1)); K.append((np.floor(g["la"][w]).astype(int) * 1000 + np.floor(g["lo"][w]).astype(int)) * 100 + np.digitize(g["z"][w], [200, 600, 1000]) * 10 + int(x[4:6]) - 5)
        H, F, K = (np.concatenate(x) for x in (H, F, K)); hh, hv = np.concatenate(hh), np.concatenate(hv); u, k = np.unique(K, return_inverse=True); n = np.bincount(k); b = n >= 400; p, q = np.bincount(k, H)[b] / n[b], np.bincount(k, F)[b] / n[b]; f = np.polyfit(p, q, 1); R.append(dict(year=y, looks=len(H), low_himawari=H.mean(), low_viirs=F.mean(), r_looks=np.corrcoef(H, F)[0, 1], hidden_himawari=hh.mean(), hidden_viirs=hv.mean(), hidden_agree=(hh == (hv > .5)).mean(), cells=int(b.sum()), r_cells=np.corrcoef(p, q)[0, 1], intercept=f[1], slope=f[0])); print("OUT VIIRS", {a: (round(float(c), 3) if a != "year" else c) for a, c in R[-1].items()}, flush=True)
    pd.DataFrame(R).round(4).to_csv("pc/viirs.csv", index=False)


def load():
    f = np.load(glob.glob("pc/**/classes.npz", recursive=True)[0]); return {s: f["Y" + s] for s in SLOT}, f["d"].astype(str), f["pre"]


def shares(Y, s, mon, sel, need):
    """Monthly low and hidden shares at time s and at 01:40 over the nights seen at both times: (low, hidden, low 01:40, hidden 01:40) x month x pixel."""
    P = Y[s].shape[1]; o = np.full((4, 6, P), np.nan, np.float32)
    for k in range(6):
        w = np.flatnonzero((mon == k + 5) & sel); x, y = Y[s][w], Y["0140"][w]; v = (x < 255) & (y < 255); n = v.sum(0); ok = n >= need
        for i, c in ((0, x), (2, y)): o[i, k] = np.where(ok, np.where(v & (c <= 200), c, 0).sum(0) / 200 / np.maximum(n, 1), np.nan); o[i + 1, k] = np.where(ok, (v & (c == 250)).sum(0) / np.maximum(n, 1), np.nan)
    return o


def cells(a, b, g, use=None, need=100, elev=False):
    """Correlation of two maps on the 2 km pixels within each 1-degree cell."""
    k = np.isfinite(a + b) & (True if use is None else use); key = np.floor(g["la"]).astype(int) * 1000 + np.floor(g["lo"]).astype(int); R = []
    for c in np.unique(key[k]):
        w = k & (key == c)
        if w.sum() < need: continue
        x, y = a[w], b[w]
        if elev: B = np.column_stack([np.ones(w.sum()), g["z"][w] / 1000, (g["z"][w] / 1000) ** 2]); x, y = (v - B @ np.linalg.lstsq(B, v, rcond=None)[0] for v in (x, y))
        R.append(dict(lat=c // 1000, lon=c % 1000, n=int(w.sum()), r=float(np.corrcoef(x, y)[0, 1]), sd=float((x + y).std() / 2)))
    return pd.DataFrame(R)


def fine(x, g):
    """A map on the 2 km pixels carried smoothly to the 500 m land pixels."""
    r0, c0 = g["r"].min() - 4, g["c"].min() - 4; sh = (g["r"].max() - r0 + 5, g["c"].max() - c0 + 5); ok = np.isfinite(x); G, W = np.zeros(sh), np.zeros(sh); i = (g["r"] - r0, g["c"] - c0); G[i], W[i] = np.where(ok, x, 0) * g["n"], ok * g["n"]; G, W = gaussian_filter(G, .5), gaussian_filter(W, .5); p = [g["R"] - r0, g["C"] - c0]; w = mc(W, p, order=1); return np.where(w > .05, mc(G, p, order=1) / np.maximum(w, 1e-9), np.nan).astype(np.float32)


def published():
    import rasterio as rio
    with rio.open(glob.glob("z19/**/kiri_slope_cloud_500m_night.tif", recursive=True)[0]) as s: return {n: np.where((a := s.read(s.descriptions.index(n) + 1)) == 65535, np.nan, a * 1e-4).astype(np.float32) for n in ("night_low", "night_high", "night_total")}


def truth(s):
    """Observers' low cloud at the stations for each time: the 03:00 mean of V1.9 plus the change between the hours in the years with both; 6 months averaged."""
    import synop_score as ss
    A = ss.coded("on/**/on_*.pkl"); A["y"] = A.t.dt.year; M = list(range(5, 11)); a = A.groupby(["STATION", "m", "h"]).L.agg(["size", "mean"]).reset_index(); a = a[a["size"] >= 30]; at = lambda h: a[a.h == h].pivot(index="STATION", columns="m", values="mean").reindex(columns=M).reindex(s.STATION).to_numpy(); b = A.groupby(["STATION", "y", "m", "h"]).L.agg(["size", "mean"]).reset_index(); b = b[b["size"] >= 15].pivot_table(index=["STATION", "y", "m"], columns="h", values="mean")  # noqa: E731
    def diff(h): x = (b[h] - b[3]).dropna().groupby(level=["STATION", "m"]).agg(["size", "mean"]); return x[x["size"] >= 5]["mean"].unstack("m").reindex(columns=M).reindex(s.STATION).to_numpy()
    rise = np.stack([(pd_.sunrise(f"2024{m:02d}15", s.lat.to_numpy(), s.lon.to_numpy()) - 900) / 60 for m in M], 1); f = np.clip((rise - 1 - 3) / 3, 0, 1); T3 = at(3); mean = lambda x: np.where(np.isfinite(x).all(1), x.mean(1), np.nan); return dict(t3=mean(T3), t2100=mean(T3 + diff(21)), tpre=mean(T3 + f * diff(6)), u2100=mean(at(21)), upre=mean(T3 + f * (at(6) - T3)), t6=mean(T3 + diff(6)), t0300=mean(T3), hour=(rise - 1).mean(1))  # noqa: E731


def inland(s):
    """Distance to the sea (km) on the 500 m grid."""
    from scipy.ndimage import distance_transform_edt as edt
    q = np.load("p/px.npz"); m = np.zeros((sj.NR, sj.NC), bool); m[q["i"], q["j"]] = True; m = ~(uniform_filter((~m).astype(np.float32), 9) > .5); i, j = ((sj.N - s.lat) / sj.D).astype(int).to_numpy(), ((s.lon - sj.W) / sj.D).astype(int).to_numpy(); R = []
    for a, b, la in zip(i, j, s.lat): w = m[max(a - 200, 0):a + 201, max(b - 260, 0):b + 261]; R.append(edt(w, sampling=(.556, .556 * np.cos(np.radians(la))))[min(a, 200), min(b, 260)])
    return np.array(R)


def airports(Y, d, pre, g, o, ver):
    import night_dev3 as d3
    S = pd.read_csv(glob.glob("mt/**/meta.csv", recursive=True)[0]); px, _ = nd.pixels(S[["lat", "lon"]].to_numpy()); k = (px >= 0).sum(1) >= 5; S, px = S[k].reset_index(drop=True), px[k]; q2 = np.where(px >= 0, g["inv"][px], -1); M = [m for m in nm.MONTHS if m >= "2024"]; yr = np.array([x[:4] >= "2024" for x in d]); rep = nd.reports(); N = {}; i0 = np.flatnonzero(yr)
    for s in SLOT:
        c = np.where(q2 >= 0, Y[s][i0][:, q2], 255); v = c < 255; n = v.sum(2); L, H = np.where(v & (c <= 200), c, 0).sum(2) / 200 / np.maximum(n, 1), (c == 250).sum(2) / np.maximum(n, 1); t = (np.stack([pre[i0][:, max(x[x >= 0][0], 0)] for x in q2], 1) if s == "pre" else np.full(L.shape, pd_.FIX[s])) + 3; a, b = np.nonzero(n >= 5); r = pd.DataFrame(dict(day=d[i0][a], p=b, L=L[a, b], H=H[a, b], t=pd.to_datetime(d[i0][a]) + pd.to_timedelta(t[a, b], unit="min"))); N[s] = nd.match(r, rep, S)
    D = d3.day(px, S, M); f = lambda x: (lambda u: (len(u), u.station.nunique(), np.average(u.low, weights=u.L), np.average(u.low, weights=1 - u.L)))(x[x.H < .5]); la, lo = S.set_index("station").lat, S.set_index("station").lon; o += ["## 1. 空港の通報（2024〜2026年、5〜10月）", "", "|空港|時刻|見えた回数|空港の数|「低い雲」の時の通報の下層雲量|「晴れ」の時|差|昼の版（15時、同じ空港）の差|比|", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]  # noqa: E731
    for s in SLOT:
        same = set(N[s].station) & set(D.station); ky = {x for x in same if KYB[0] < la[x] < KYB[1] and KYB[2] < lo[x] < KYB[3]}
        for n_, K in (("全国", same), ("九州", ky)):
            if not K: continue
            a, b = f(N[s][N[s].station.isin(K)]), f(D[D.station.isin(K)]); q = (a[2] - a[3]) / (b[2] - b[3]); o.append(f"|{n_}|{NAME[s]}|{a[0]}|{a[1]}|{a[2]:.3f}|{a[3]:.3f}|**{a[2] - a[3]:.3f}**|{b[2] - b[3]:.3f}|{100 * q:.0f}%|"); ver.setdefault(s, {})
            if n_ == "全国": ver[s]["airport"] = bool(q >= .8); ver[s]["airport_ratio"] = round(float(q), 3)
    o += [""]; E = []
    for s in ("2100", "0300", "pre"):               # not a criterion: does the change during the night agree with the airports?
        x = N[s].merge(N["0140"], on=["day", "station"], suffixes=("", "0")); x["ds"] = (x.L + .7 * x.H) - (x.L0 + .7 * x.H0); x["dr"] = x.low - x.low0; c = x.groupby("station").agg(n=("ds", "size"), ds=("ds", "mean"), dr=("dr", "mean")); c = c[c.n >= 150]; E.append(f"- {NAME[s]}−1時40分：{len(c)}空港、通報の変化の平均 {100 * c.dr.mean():+.1f}、衛星 {100 * c.ds.mean():+.1f} ポイント、空港間の相関 {c.ds.corr(c.dr):.2f}、差の絶対値の平均 {100 * (c.ds - c.dr).abs().mean():.1f}（変化なしとした時 {100 * c.dr.abs().mean():.1f}）。同じ晩どうしの変化の相関 {x.ds.corr(x.dr):.2f}（{len(x)}組）")
    o += ["参考（条件ではない）：夜のあいだの変化を、同じ晩に両方の時刻の通報がある空港で比べる（隠れた時は0.7と数える）。", "", *E, ""]


def observers(F, V, g, o, ver, rng):
    import kyushu_month as km
    s = km.setup()[1].copy(); T = truth(s)
    for k, v in T.items(): s[k] = v
    P = s[["lat", "lon"]].to_numpy(); s["nl"], s["nh"] = km.sample(V["night_low"], P), km.sample(V["night_high"], P)
    for k in F: s["l" + k], s["h" + k] = km.sample(F[k][0], P), km.sample(F[k][1], P)
    s = s[s.t3.notna() & s.nl.notna()].reset_index(drop=True); P = s[["lat", "lon"]].to_numpy(); dist = lambda P: np.stack([111.2 * np.hypot(P[:, 0] - x[0], (P[:, 1] - x[1]) * np.cos(np.radians(x[0]))) for x in P]); X = lambda s: np.column_stack([np.ones(len(s)), np.clip(s.z.to_numpy() / 1000, 0, 2)])  # noqa: E731
    def total(s, l, h, T):               # visible + hidden x (elevation formula + regional term), without the stations within 40 km
        P = s[["lat", "lon"]].to_numpy(); far = dist(P) >= 40; x = X(s); pi = (T - l) / h; ab = np.stack([np.linalg.lstsq(x[far[i]], pi[far[i]], rcond=None)[0] for i in range(len(s))]); full = np.linalg.lstsq(x, pi, rcond=None)[0]; return np.clip(l + h * ((x * ab).sum(1) + km.field(P, pi - x @ full, np.ones(len(s)), 75, 1)), 0, 1), full
    N1, _ = total(s, s.nl.to_numpy(), s.nh.to_numpy(), s.t3.to_numpy()); s["N1"] = N1; e3 = 100 * abs(N1 - s.t3).mean(); o += ["## 2. 気象台の目視（40 km以内の地点を抜いて予測した総量）", "", f"3時の目視がある地点 {len(s)}。V1.9の夜の総量を同じやり方で作り直した時の、3時に対する誤差は {e3:.2f} ポイント。", ""]; C = lambda x: f"{x[0]:+.2f}（{x[1]:+.2f}〜{x[2]:+.2f}）"  # noqa: E731
    for k in ("2100", "pre"):
        for tc, lab in ((f"t{k}", ""), (f"u{k}", "（年をそろえない目視、参考）")):
            u = s[s[tc].notna() & s["l" + k].notna()].reset_index(drop=True); Tn = u[tc].to_numpy(); P = u[["lat", "lon"]].to_numpy(); far = dist(P) >= 40; box = np.array([f"{int(a)}_{int(b)}" for a, b in P]); sh = Tn - u.N1.to_numpy(); nat = np.array([sh[far[i]].mean() for i in range(len(u))]); B0 = np.clip(u.N1 + nat, 0, 1).to_numpy(); B1 = np.clip(u.N1 + nat + km.field(P, sh - nat, np.ones(len(u)), 75, 1), 0, 1).to_numpy(); S1, full = total(u, u["l" + k].to_numpy(), u["h" + k].to_numpy(), Tn); ds = ((u["l" + k] + .7 * u["h" + k]) - (u.nl + .7 * u.nh)).to_numpy(); sh2 = Tn - u.N1.to_numpy() - ds; S2 = np.clip(u.N1 + ds + np.array([sh2[far[i]].mean() for i in range(len(u))]), 0, 1).to_numpy(); G = {"全国": np.ones(len(u), bool), "九州（北緯30〜34度）": u.ky.to_numpy(bool), "標高400 m以上": u.z.to_numpy() >= 400, "南西諸島": u.isl.to_numpy(bool), "ほか": ~(u.ky | u.isl).to_numpy(bool)}
            o += [f"### {NAME[k]}{lab}", "", f"地点 {len(u)}。目視の下層雲量の平均：3時 {100 * u.t3.mean():.1f}% → この時刻 {100 * Tn.mean():.1f}%" + (f"（日の出の1時間前＝平均 {u.hour.mean():.1f}時）" if k == "pre" else "") + f"。衛星の変化（見えた低い雲＋隠れた×0.7、1時40分から）{100 * ds.mean():+.1f}。隠れた時刻の補正の割合：{full[0]:.3f} ＋ {full[1]:+.3f}×標高km", "", "|方法|" + "|".join(f"{n}（{int(m.sum())}）" for n, m in G.items()) + "|地点間の相関|", "|---|" + "---:|" * (len(G) + 1)]
            for n, v in (("V1.9の夜の総量＋全国共通の差", B0), ("V1.9の夜の総量＋まわりの地点の差の補間", B1), ("V1.9の夜の総量＋衛星の変化＋全国共通の差（参考）", S2), ("**この時刻の地図（まわりの地点で合わせる）**", S1)): o.append(f"|{n}|" + "|".join((f"{100 * abs(v - Tn)[m].mean():.2f}（{100 * (v - Tn)[m].mean():+.1f}）" if m.any() else "—") for m in G.values()) + f"|{np.corrcoef(v, Tn)[0, 1]:.2f}|")
            b = {n: boot_(100 * (abs(S1 - Tn) - abs(v - Tn)), box, rng) for n, v in (("B0", B0), ("B1", B1))}; b2 = boot_(100 * (abs(S2 - Tn) - abs(B0 - Tn)), box, rng); obs = Tn - u.t3.to_numpy(); Z = np.column_stack([np.ones(len(u)), np.clip(u.z / 1000, 0, 2), u.lat - 36, u.lon - 137]); rs = lambda x: x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]; o += ["", "誤差の平均（かっこ内はずれ）、ポイント。", "", f"- この時刻の地図 − V1.9の夜＋全国共通の差：**{C(b['B0'])}**", f"- この時刻の地図 − V1.9の夜＋まわりの地点の差の補間（厳しい比較）：**{C(b['B1'])}**", f"- 参考：V1.9の夜＋衛星の変化＋全国共通の差 − V1.9の夜＋全国共通の差：{C(b2)}", f"- 3時からの変化の地点間の相関（目視と衛星）{np.corrcoef(obs, ds)[0, 1]:.2f}、標高・緯度・経度をそろえると {np.corrcoef(rs(obs), rs(ds))[0, 1]:.2f}。変化のSD：目視 {100 * obs.std():.1f}、衛星 {100 * ds.std():.1f} ポイント", ""]  # noqa: E731
            if not lab:
                h3 = ((u.l0300 + .7 * u.h0300) - (u.nl + .7 * u.nh)).to_numpy(); d3 = ds - h3; o += [f"事後の確認：3時からの変化だけをひまわりから取ると（{NAME[k]}−3時）、目視との相関 {np.corrcoef(obs, d3)[0, 1]:.2f}（標高・緯度・経度をそろえると {np.corrcoef(rs(obs), rs(d3))[0, 1]:.2f}）、平均 {100 * d3.mean():+.1f}、SD {100 * d3.std():.1f}。", "", "|事後の確認：地点の種類|地点|目視の変化（3時から）|衛星の変化（3時から）|衛星の変化（1時40分から）|", "|---|---:|---:|---:|---:|"]; inl = inland(u)
                for t, w in (("海から30 km以上の内陸", inl >= 30), ("うち標高200 m以上", (inl >= 30) & (u.z >= 200)), ("海から10〜30 km", (inl >= 10) & (inl < 30)), ("海から10 km未満", inl < 10)):
                    if np.sum(w) >= 3: w = np.asarray(w); o.append(f"|{t}|{int(w.sum())}|{100 * obs[w].mean():+.1f}|{100 * d3[w].mean():+.1f}|{100 * ds[w].mean():+.1f}|")
                o.append("")
            if not lab: ver.setdefault(k, {}); ver[k]["observers"], ver[k]["strict"] = bool(b["B0"][2] < 0), bool(b["B1"][2] < 0)
    return s


boot_ = ns.boot


def metar():
    """Airport reports at 11-13 and 18-21 UTC (21:00 JST and before sunrise), 2024-2026, added to those of the night check (one connection, pauses)."""
    import io, time
    import night as nt
    S = pd.read_csv(glob.glob("mt/**/meta.csv", recursive=True)[0]); D = [pd.read_pickle(glob.glob("mt/**/mt.pkl", recursive=True)[0])]; H = ("https://mesonet.agron.iastate.edu", "https://iem.weather.im")
    for y in (2024, 2025, 2026):
        for m in range(5, 11):
            a0 = pd.Timestamp(y, m, 1); e = a0 + pd.offsets.MonthBegin(1); p = [("network", "JP__ASOS"), *[("data", f) for f in ("metar", "skyc1", "skyc2", "skyc3", "skyc4", "skyl1", "skyl2", "skyl3", "skyl4", "vsby")], ("year1", a0.year), ("month1", a0.month), ("day1", a0.day), ("year2", e.year), ("month2", e.month), ("day2", e.day), ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"), ("missing", "M"), ("trace", "T"), ("direct", "no"), ("report_type", "3")]
            for k in range(6):
                try: a = pd.read_csv(io.StringIO(nt.get(H[k % 2] + "/cgi-bin/request/asos.py", tries=1, params=p).text), comment="#", dtype=str); a["t"] = pd.to_datetime(a.valid, errors="coerce"); a = a[a.station.isin(S.station) & a.t.dt.hour.isin([11, 12, 13, 18, 19, 20, 21]) & a.t.dt.minute.isin([0, 30])]; assert len(a) > 500, len(a); D.append(a.drop(columns="valid")); print("OUT", y, m, len(a), "airports at 12 UTC", a[a.t.dt.hour == 12].station.nunique(), "at 20 UTC", a[a.t.dt.hour == 20].station.nunique(), flush=True); break
                except Exception as x: print("OUT retry", y, m, str(x)[:80], flush=True); time.sleep(20 * (k + 1))  # noqa: BLE001
            else: raise SystemExit("no data")
            time.sleep(6)
    Path("mt2").mkdir(exist_ok=True); S.to_csv("mt2/meta.csv", index=False); pd.concat(D).drop_duplicates(["station", "t"]).to_pickle("mt2/mt.pkl")


def score():
    rng = np.random.default_rng(0); Y, d, pre = load(); g = pv.geometry(); q = np.load("p/px.npz"); mon = np.array([int(x[4:6]) for x in d]); half = ((pd.to_datetime(d) - pd.Timestamp("2020-08-01")).days // 10 % 2).to_numpy().astype(bool); every = np.ones(len(d), bool); V = published(); full = lambda x: (lambda o: (o.__setitem__((q["i"], q["j"]), x), o)[1])(np.full((sj.NR, sj.NC), np.nan, np.float32)); ver = {}; o = ["# 宵と夜明け前の低い雲：3つの確かめ", "", "手順と決まり：docs/PREDAWN_PLAN.md（規則は2023年のVIIRSだけで決め、ここまで目視・空港・2024年以降は見ていない）", ""]; X = {}; F = {}; ky = (g["la"] > KYB[0]) & (g["la"] < KYB[1]) & (g["lo"] > KYB[2]) & (g["lo"] < KYB[3])  # noqa: E731
    vi = pd.read_csv(glob.glob("pc/**/viirs.csv", recursive=True)[0]); o += ["## 0. ひまわりの判定とVIIRSの判定（1時40分ごろ、条件ではない）", "", "|年|比べた画素の数|低い雲（ひまわり）|低い雲（VIIRS）|1回ごとの相関|隠れた（ひまわり／VIIRS）|区画×月×標高の平均の相関|傾き|", "|---|---:|---:|---:|---:|---|---:|---:|", *(f"|{int(r.year)}{'（規則を決めた年）' if r.year == 2023 else ''}|{int(r.looks):,}|{100 * r.low_himawari:.1f}%|{100 * r.low_viirs:.1f}%|{r.r_looks:.2f}|{100 * r.hidden_himawari:.1f}%／{100 * r.hidden_viirs:.1f}%|{r.r_cells:.2f}|{r.slope:.2f}|" for r in vi.itertuples()), ""]
    for s in ("2100", "0300", "pre"): X[s] = shares(Y, s, mon, every, 40); F[s] = tuple(full(np.clip(V[n][q["i"], q["j"]] + fine((X[s][k] - X[s][k + 2]).mean(0), g), 0, 1)) for k, n in ((0, "night_low"), (1, "night_high")))
    k0 = len(o); airports(Y, d, pre, g, o, ver); print("\n".join(o[k0:]), flush=True); k0 = len(o); st = observers(F, V, g, o, ver, rng); print("\n".join(o[k0:]), flush=True); o += ["## 3. 再現性（日付の2組、「その時刻−1時40分」の2 km画素の地図、1度区画の中）", "", "|時刻|量|区画|相関の中央値|四分位|正の区画|九州の中央値|", "|---|---|---:|---:|---|---:|---:|"]; CE = {}
    for s in ("2100", "0300", "pre"):
        A, B = (shares(Y, s, mon, h, 15) for h in (half, ~half)); ch = lambda t, k: (t[k] - t[k + 2]).mean(0); a, b = ch(A, 0), ch(B, 0); c, e = ch(A, 1), ch(B, 1)  # noqa: E731
        for n, x, y, el in (("見えた低い雲（条件）", a, b, False), ("見えた低い雲、標高をそろえた差", a, b, True), ("隠れた割合", c, e, False), ("総量（隠れた×0.7）", a + .7 * c, b + .7 * e, False)):
            R = cells(x, y, g, elev=el); K = R[R.lat.between(30, 33) & R.lon.between(129, 131)]; o.append(f"|{NAME[s]}|{n}|{len(R)}|**{R.r.median():.2f}**|{R.r.quantile(.25):.2f}〜{R.r.quantile(.75):.2f}|{100 * (R.r > 0).mean():.0f}%|{K.r.median():.2f}|")
            if "条件" in n: CE[s] = R; ver.setdefault(s, {}); ver[s]["dates"] = bool(R.r.median() >= .5 and (R.r > 0).mean() >= .8); ver[s]["dates_r"] = round(float(R.r.median()), 3)
    o += ["", "## 判定", ""]
    for s in ("2100", "pre"): v = {**dict(airport=False, observers=False, strict=False, dates=False), **ver[s]}; ver[s] = v; ok = v["airport"] and v["observers"] and v["dates"]; v["adopt"] = bool(ok); o.append(f"- **{NAME[s]}**：1 空港 {'○' if v['airport'] else '×'}、2 目視 {'○' if v['observers'] else '×'}（厳しい比較 {'○' if v['strict'] else '×'}）、3 再現性 {'○' if v['dates'] else '×'} → **{'3つとも満たす。層として加える' if ok else '加えない'}**")
    # what changes during the night, by position in the terrain
    z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; m = np.zeros_like(z); m[q["i"], q["j"]] = 1; loc = uniform_filter(z, 21) / np.maximum(uniform_filter(m, 21), 1e-3); rel = np.bincount(g["inv"], (z - loc)[q["i"], q["j"]]) / g["n"]; lc = np.bincount(g["inv"], loc[q["i"], q["j"]]) / g["n"]; o += ["", "## 夜のあいだの変わり方（見えた低い雲、%。2 km画素、5〜10月の平均）", "", "まわり10 km四方の平均標高が150 m以上の内陸で、その平均からの高低差ごと。", "", "|範囲|まわりとの高低差|画素|21時|1時40分|3時|夜明け前|夜明け前−21時|隠れた（1時40分）|", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for n_, u in (("九州", ky), ("全国", np.ones(len(ky), bool))):
        for a, b, t in ((-9e3, -150, "谷・盆地の底（150 m以上低い）"), (-150, -50, "低い（50〜150 m）"), (-50, 50, "ほぼ同じ"), (50, 150, "高い（50〜150 m）"), (150, 9e3, "尾根・山頂（150 m以上高い）")): w = u & (lc >= 150) & (rel >= a) & (rel < b); v = [100 * np.nanmean(X[s][k].mean(0)[w]) for s, k in (("2100", 0), ("pre", 2), ("0300", 0), ("pre", 0))]; o.append(f"|{n_}|{t}|{int(w.sum())}|" + "|".join(f"{x:.1f}" for x in v) + f"|{v[3] - v[0]:+.1f}|{100 * np.nanmean(X['pre'][3].mean(0)[w]):.1f}|")
    o += ["", "月ごと（九州、谷・盆地の底と尾根・山頂、夜明け前−1時40分、ポイント）", "", "|位置|" + "|".join(f"{m}月" for m in range(5, 11)) + "|", "|---|" + "---:|" * 6]
    for t, w in (("谷・盆地の底", ky & (lc >= 150) & (rel < -150)), ("尾根・山頂", ky & (lc >= 150) & (rel >= 150))): o.append(f"|{t}|" + "|".join(f"{100 * np.nanmean((X['pre'][0, k] - X['pre'][2, k])[w]):+.1f}" for k in range(6)) + "|")
    PL = (("人吉盆地", 32.21, 130.75), ("都城盆地", 31.73, 131.07), ("日田盆地", 33.32, 130.94), ("由布院", 33.265, 131.355), ("阿蘇谷", 32.955, 131.10), ("大口盆地", 32.05, 130.61), ("三次盆地", 34.80, 132.85), ("大洲盆地", 33.51, 132.55), ("津山盆地", 35.06, 134.00), ("亀岡盆地", 35.02, 135.56), ("豊岡盆地", 35.54, 134.82), ("高山盆地", 36.14, 137.25), ("遠野盆地", 39.33, 141.53), ("富良野盆地", 43.34, 142.39), ("釧路湿原", 43.08, 144.40), ("屋久島山頂部", 30.335, 130.505), ("霧島山", 31.93, 130.86), ("九重山", 33.085, 131.25), ("祖母山", 32.83, 131.35), ("市房山", 32.31, 131.10)); o += ["", "## 場所の例（見えた低い雲、%。半径3 km）", "", "|場所|21時|1時40分|3時|夜明け前|10月：21時|1時40分|3時|夜明け前|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, a, b in PL: w = 111.2 * np.hypot(g["la"] - a, (g["lo"] - b) * np.cos(np.radians(a))) < 3; o.append(f"|{n}|" + "|".join(f"{100 * np.nanmean((X[s][k].mean(0) if t is None else X[s][k, t])[w]):.0f}" for t in (None, 5) for s, k in (("2100", 0), ("pre", 2), ("0300", 0), ("pre", 0))) + "|")
    Path("res").mkdir(exist_ok=True); [CE[s].round(3).to_csv(f"res/cells_{s}.csv", index=False) for s in CE]; json.dump(ver, open("res/verdict.json", "w"), indent=1); Path("res/README.md").write_text("\n".join(o) + "\n"); np.savez_compressed("pc/change.npz", **{s: X[s].astype(np.float32) for s in X}); print("\n".join(o)); print("OUT", json.dumps(ver))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
