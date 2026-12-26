"""GK2A visible images against the 08:00 map (docs/SLOPE_GK2A_PLAN.md). fetch MONTH | classify | count YEAR | score"""
import sys, glob, re, json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, slope_v1 as sv, hima500 as hm
B = "https://noaa-gk2a-pds.s3.amazonaws.com"; LON0, KF, C0, CH = 128.2, 81701355.61335742 / 2 ** 16, 10999.5, 1375; HRS = (23, 1); WARM = (5, 6, 7, 8, 9, 10); HV = ("fix", "kiri"); VER = ("V1.2", "V1.3")


def nav(lat, lon, z):
    """0-based fractional 0.5 km row / column of the GK2A full disk for a point at height z (m)."""
    a, o = np.radians(lat), np.radians(np.asarray(lon) - LON0); q = (6356.7523 / 6378.137) ** 2; c = np.arctan(q * np.tan(a)); rl = 6356.7523 / np.sqrt(1 - (1 - q) * np.cos(c) ** 2) + z / 1000
    r1, r2, r3 = 42164 - rl * np.cos(c) * np.cos(o), -rl * np.cos(c) * np.sin(o), rl * np.sin(c); rn = np.sqrt(r1 ** 2 + r2 ** 2 + r3 ** 2); return C0 + np.degrees(np.arcsin(-r3 / rn)) * KF, C0 + np.degrees(np.arctan(-r2 / r1)) * KF


def fetch(month):
    import requests, h5py, fsspec
    from scipy.ndimage import map_coordinates as mc
    q = np.load("p/px.npz"); la, lo, z = sj.latc(q["i"]), sj.lonc(q["j"]), q["z"].astype(np.float32); R, C = nav(la, lo, z); w = [int(R.min()) // CH * CH, (int(R.max()) // CH + 1) * CH, int(C.min()) // CH * CH, (int(C.max()) // CH + 1) * CH]; ys, xs = np.unique(R // CH).astype(int), np.unique(C // CH).astype(int); used = {(int(a), int(b)) for a, b in zip(R // CH, C // CH)}; print("OUT window", w, "chunks", len(used), "of", len(ys) * len(xs), flush=True)
    T = [pd.Timestamp(t) for t in sj.times(month) if t.hour in HRS]
    def one(t):
        u = f"{B}/AMI/L1B/FD/{t:%Y%m/%d/%H}/gk2a_ami_le1b_vi006_fd005ge_{t:%Y%m%d%H%M}.nc"; err = None
        for _ in range(3):
            try:
                if requests.head(u, timeout=60).status_code == 404: return None
                D = np.full((w[1] - w[0], w[3] - w[2]), -999, np.float32)
                with fsspec.filesystem("http", block_size=2 ** 20, skip_instance_cache=True).open(u) as fh, h5py.File(fh) as f:
                    g, o, c = (float(np.ravel(f.attrs[k])[0]) for k in ("DN_to_Radiance_Gain", "DN_to_Radiance_Offset", "Radiance_to_Albedo_c")); d = f["image_pixel_values"]; assert abs(np.degrees(float(np.ravel(f.attrs["sub_longitude"])[0])) - LON0) < .01
                    for a in ys:
                        for b in xs:
                            if (a, b) not in used: continue
                            x = d[a * CH:(a + 1) * CH, b * CH:(b + 1) * CH]; D[a * CH - w[0]:(a + 1) * CH - w[0], b * CH - w[2]:(b + 1) * CH - w[2]] = np.where((x >> 14) < 2, ((x & 0x0FFF) * g + o) * c * 100, -999)
                mu = sj.cosz(t.to_pydatetime(), la, lo); v = mc(D, [R - w[0], C - w[2]], order=1); return np.where((v >= 0) & (mu > .15), np.clip(v / np.maximum(mu, .15) * 2, 0, 250), 255).astype(np.uint8)
            except Exception as e: err = e  # noqa: BLE001
        print("OUT FAIL", t, type(err).__name__, str(err)[:90], flush=True); return None
    import multiprocessing as mp, time                                       # one process per scene: a cut-off source file can stall the reader for ever
    def work(n):
        a = one(T[n])
        if a is not None: np.save(f"tmp/{n}.npy", a)
    Path("tmp").mkdir(exist_ok=True); run, todo = {}, list(range(len(T)))
    while run or todo:
        while todo and len(run) < 3: n = todo.pop(0); run[n] = (mp.get_context("fork").Process(target=work, args=(n,)), time.time()); run[n][0].start()
        for n, (pr, t0) in list(run.items()):
            if not pr.is_alive(): pr.join(); run.pop(n)
            elif time.time() - t0 > 240: pr.kill(); pr.join(); run.pop(n); print("OUT TIMEOUT", T[n], flush=True)
        time.sleep(.2)
    G_ = [n for n in range(len(T)) if Path(f"tmp/{n}.npy").exists()]; A, K = [np.load(f"tmp/{n}.npy") for n in G_], [T[n].isoformat() for n in G_]
    A = np.array(A); Path("g").mkdir(exist_ok=True)
    for c, k in enumerate(np.array_split(np.arange(len(z)), sj.NCH)): np.savez_compressed(f"g/c{c}_{month}.npz", a=A[:, k])
    h = np.array([pd.Timestamp(str(t)).hour for t in K]); np.savez_compressed(f"g/m_{month}.npz", t=np.array(K), s=np.full(len(K), 1)); print("OUT", month, "scenes", len(K), "of", len(T), "missing %.3f" % (A == 255).mean(), {int(x): "median code %.0f" % np.median(A[h == x][:, ::50][A[h == x][:, ::50] < 255]) for x in HRS if (h == x).any()})


def classify():
    """Ground position against land cover (GK2A only), then the kiri rule with GK2A's own clear-sky brightness."""
    import slope_geocheck3 as g3, slope_geocheck2 as g2, os
    from scipy.ndimage import uniform_filter, maximum_filter, minimum_filter
    g2.HM = {h: g2.HM[h] for h in HRS}
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3"); q = np.load("p/px.npz"); Z = np.zeros((sj.NR, sj.NC), np.float32); Z[q["i"], q["j"]] = q["z"]; H = g3.H; W = {k: g3.cover(*v) for k, v in g3.SITES.items()}; F = sorted(glob.glob("g/**/m_*.npz", recursive=True)); R = []
    for f in F:
        mo = Path(f).stem[2:]; fl = {k: str(Path(f).parent / f"c{k}_{mo}.npz") for k in range(sj.NCH)}; fl["m"] = f; G = g2.clear(fl, q)
        for key, (w, s) in g3.SITES.items():
            i, j = int(round((sj.N - s - .5) / sj.D)), int(round((w - sj.W) / sj.D)); zz = Z[i:i + 100, j:j + 100]; flat = (maximum_filter(zz, 3) - minimum_filter(zz, 3) < 40) & (zz > 0)
            for h in HRS:
                S = {(a, b): G[h][i + a:i + a + 100, j + b:j + b + 100] for a in range(-H, H + 1) for b in range(-H, H + 1)}; m = flat & np.logical_and.reduce([np.isfinite(x) for x in S.values()])
                if m.sum() < 500: continue
                bf = uniform_filter(m.astype(float), 21); hp = lambda x: (x - uniform_filter(np.where(m, np.nan_to_num(x), 0), 21) / np.maximum(bf, 1e-6))[m]; X = np.stack([hp(x) for x in W[key] if x[m].std() > .01], 1); U, sv_, _ = np.linalg.svd(X - X.mean(0), full_matrices=False); U = U[:, sv_ > sv_[0] * 1e-3]; r2 = np.zeros((2 * H + 1,) * 2)  # noqa: E731
                for (a, b), x in S.items(): u = hp(x); u = u - u.mean(); r2[a + H, b + H] = ((U.T @ u) ** 2).sum() / (u @ u)
                a, b = np.unravel_index(r2.argmax(), r2.shape)
                if 0 < a < 2 * H and 0 < b < 2 * H: pf = lambda l, c, u: .5 * (l - u) / (l - 2 * c + u); R.append(dict(month=mo, region=key, hour=h, dy=a - H + pf(r2[a - 1, b], r2[a, b], r2[a + 1, b]), dx=b - H + pf(r2[a, b - 1], r2[a, b], r2[a, b + 1]), peak=r2.max(), zero=r2[H, H]))  # noqa: E731
    D = pd.DataFrame(R); U = D[D.peak > .4]; x = U.groupby("hour")[["dy", "dx"]]; print("OUT position, map pixels, south / east positive; usable", len(U), "of", len(D)); print(x.median().round(3).to_string()); print("OUT IQR"); print((x.quantile(.75) - x.quantile(.25)).round(3).to_string()); print("OUT by month"); print(U.groupby(["hour", "month"])[["dy", "dx"]].median().round(2).to_string()); Path("gy").mkdir(exist_ok=True); D.round(3).to_csv("gy/position.csv", index=False); json.dump({str(h): [float(v) for v in x.median().loc[h]] for h in HRS}, open("gy/position.json", "w"))
    M = [np.load(f) for f in F]; mo = [Path(f).stem[2:] for f in F]; t = pd.to_datetime(np.concatenate([m["t"] for m in M]), format="ISO8601"); hod = np.asarray(t.hour); mon = np.asarray((t + pd.Timedelta(hours=9)).month); e = np.cumsum([0] + [len(m["t"]) for m in M])
    for k in range(sj.NCH):
        a = np.concatenate([np.load(str(Path(f).parent / f"c{k}_{m}.npz"))["a"] for f, m in zip(F, mo)]); y = sj.classify(a, np.zeros(a.shape, bool), hod, mon, np.ones(len(t), bool)); [np.savez_compressed(f"gy/y{k}_{m}.npz", y=y[e[i]:e[i + 1]]) for i, m in enumerate(mo)]; print("OUT chunk", k, a.shape, "cloud", {h: round(float((y[hod == h][y[hod == h] < 255] == 1).mean()), 3) for h in HRS}, flush=True)
    [np.savez_compressed(f"gy/t_{m}.npz", t=M[i]["t"]) for i, m in enumerate(mo)]


def offs():
    """Ground position by month and hour: median over at least six flat sites, else the median of the hour."""
    D = pd.read_csv(glob.glob("gy/**/position.csv", recursive=True)[0]); D = D[D.peak > .4]; return lambda m, h: [float(v) for v in (lambda x: x if len(x) >= 6 else D[D.hour == h])(D[(D.month == m) & (D.hour == h)])[["dy", "dx"]].median()]


class Look:
    """Reads the GK2A pixel that shows the cloud above each ground pixel."""
    def __init__(s, q):
        s.i, s.j = q["i"].astype(np.int32), q["j"].astype(np.int32); la, lo, s.z = sj.latc(s.i), sj.lonc(s.j), q["z"].astype(np.float32); e = .01; R, C = nav(la, lo, s.z); R1, C1 = nav(la, lo, s.z + 1000); dR, dC = (R1 - R) / 1000, (C1 - C) / 1000; Ra, Ca = nav(la + e, lo, s.z); Ro, Co = nav(la, lo + e, s.z); a, b, c, d = (Ra - R) / e, (Ro - R) / e, (Ca - C) / e, (Co - C) / e; det = a * d - b * c
        s.ula, s.ulo = ((d * dR - b * dC) / det).astype(np.float32), ((a * dC - c * dR) / det).astype(np.float32); s.full = np.full((sj.NR, sj.NC), -1, np.int32); s.full[s.i, s.j] = np.arange(len(la)); s.zz = np.zeros((sj.NR, sj.NC), np.float32); s.zz[s.i, s.j] = s.z

    def fixed(s):
        from scipy.ndimage import gaussian_filter as gf
        w = gf((s.full >= 0).astype(np.float32), 10); return np.maximum((gf(s.zz, 10) / np.maximum(w, 1e-6))[s.i, s.j] + 1200, s.z)

    def index(s, H, off):
        zg = s.z
        for _ in range(4): gi, gj = s.i - s.ula * (H - zg) / sj.D + off[0], s.j + s.ulo * (H - zg) / sj.D + off[1]; a, b = np.clip(np.round(gi).astype(np.int32), 0, sj.NR - 1), np.clip(np.round(gj).astype(np.int32), 0, sj.NC - 1); zg = s.zz[a, b]
        return s.full[a, b]


def count(year):
    import slope_v13 as v13, slope_v12_full as v12
    q = np.load("p/px.npz"); G = v12.geo(); Mv = v13.Mover(G, q); L = Look(q); P = len(q["z"]); O = v12.offsets(); of = offs(); HF = L.fixed(); print("OUT mean fixed height above ground %.0f m, displacement %.2f pixels" % ((HF - L.z).mean(), np.hypot(L.ula, L.ulo).mean() * 1200 / sj.D)); names = [*VER, *HV]
    N = np.zeros((2, P), np.uint16); K = {v: np.zeros((2, P), np.uint16) for v in names}; N2 = np.zeros(P, np.uint16); K2 = {v: np.zeros((2, P), np.uint16) for v in names}; hs = []
    for f in sorted(glob.glob(f"gy/**/t_{year}-*.npz", recursive=True)):
        m = Path(f).stem[2:]; off = {h: of(m, h) for h in HRS}; IF = {h: L.index(HF, off[h]) for h in HRS}; tg = [pd.Timestamp(str(x)) for x in np.load(f)["t"]]; yg = np.concatenate([np.load(str(Path(f).parent / f"y{k}_{m}.npz"))["y"] for k in range(sj.NCH)], 1); h = np.load(glob.glob(f"hh/**/hh_{m}.npz", recursive=True)[0]); T = list(pd.to_datetime(h["t"], format="ISO8601")); HH = h["h"]
        C = {"V1.2": np.concatenate([np.load(glob.glob(f"cl/**/p2_{m}_{k}.npz", recursive=True)[0])["y"] for k in range(sv.NCH)], 1), "V1.3": np.concatenate([np.load(glob.glob(f"y/**/c{k}_{m}.npz", recursive=True)[0])["y"] for k in range(sv.NCH)], 1)}; hold = {}
        for a, t in enumerate(tg):
            if t not in T: continue
            i = T.index(t); hk = HRS.index(t.hour); jst = t + pd.Timedelta(hours=9)
            if jst.month not in WARM: continue
            if h["ok"][i]: _, H = Mv.index(Mv.field(HH[i]), O[(f"{t:%Y-%m}", int(h["s"][i]), t.hour)], 0); hs.append((float((H - L.z)[C["V1.3"][i] == 1].mean()), hk)); ik = L.index(H, off[t.hour])
            else: ik = IF[t.hour]
            Y = {v: C[v][i] for v in VER}; Y["fix"], Y["kiri"] = (np.where(x >= 0, yg[a][x], 255) for x in (IF[t.hour], ik)); w = np.logical_and.reduce([Y[v] <= 1 for v in names]); N[hk] += w; [np.add(K[v][hk], w & (Y[v] == 1), out=K[v][hk], casting="unsafe") for v in names]; d = f"{jst:%Y%m%d}"; Y["w"] = w
            if d in hold and hold[d][0] != hk: w2 = w & hold[d][1]["w"]; N2 += w2; [np.add(K2[v][x], w2 & (Z[v] == 1), out=K2[v][x], casting="unsafe") for x, Z in ((hk, Y), hold[d]) for v in names]; hold.pop(d)
            else: hold[d] = (hk, Y)
        print("OUT", m, len(tg), "scenes; position", {h: np.round(v, 2).tolist() for h, v in off.items()}, "median n", np.median(N, 1), flush=True)
    hs = np.array(hs); print("OUT mean kiri cloud height above ground (m)", {HRS[k]: round(float(np.nanmean(hs[hs[:, 1] == k, 0]))) for k in (0, 1) if (hs[:, 1] == k).any()}); Path("ct").mkdir(exist_ok=True); np.savez_compressed(f"ct/ct_{year}.npz", N=N, N2=N2, **{f"K_{v}": x for v, x in K.items()}, **{f"K2_{v}": x for v, x in K2.items()})


def light(q):
    """Mean cosine of the angle between sun and slope over the sun height, May-October, by hour."""
    import slope_geocheck2 as g2
    z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; la = sj.latc(np.arange(sj.NR))[:, None]; dn, de = np.gradient(z, 555.0, axis=0), np.gradient(z, axis=1) / (555.0 * np.cos(np.radians(la))); n = np.stack([-de, dn, np.ones_like(z)]); n /= np.sqrt((n ** 2).sum(0)); o = {}
    for h in HRS:
        s = 0
        for m in WARM: v = np.stack([g2.sun(datetime(2025, m, 15 - (h == 23), h, sj_min(h), tzinfo=timezone.utc), a, 137.) for a in np.arange(24.5, 46, 1)], 1); u = np.stack([np.interp(la[:, 0], np.arange(24.5, 46, 1), x) for x in v]); s = s + np.clip(np.einsum("kr,krc->rc", u.astype(np.float32), n), 0, None) / np.maximum(u[2], .15)[:, None] / len(WARM)
        o[h] = s
    return o


def sj_min(h): return dict(sj.HM)[h]


def score():
    from scipy.ndimage import uniform_filter
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); F = [np.load(f) for f in sorted(glob.glob("ct/**/ct_*.npz", recursive=True))]; S = {k: sum(f[k].astype(np.float32) for f in F) for k in F[0].files}; names = [*VER, *HV]; z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; I = light(q); full = lambda x: (lambda o: (o.__setitem__((q["i"], q["j"]), x), o)[1])(np.full((sj.NR, sj.NC), np.nan, np.float32))  # noqa: E731, E741
    A = {(v, k): full(np.where(S["N"][k] >= 30, S[f"K_{v}"][k] / np.maximum(S["N"][k], 1), np.nan)) for v in names for k in (0, 1)}; A.update({(v, 2): full(np.where(S["N2"] >= 30, (S[f"K2_{v}"][0] - S[f"K2_{v}"][1]) / np.maximum(S["N2"], 1), np.nan)) for v in names}); cc = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if len(a) > 300 and a.std() > 0 and b.std() > 0 else np.nan; R, sh = [], []  # noqa: E731
    for a in range(0, sj.NR, 200):
        for o in range(0, sj.NC, 200):
            s = np.s_[a:a + 200, o:o + 200]; d = dict(lat=int(sj.N - 1 - a / 200), lon=int(sj.W + o / 200))
            for k in (0, 1, 2):
                m = (z[s] >= 200) & np.logical_and.reduce([np.isfinite(A[(v, k)][s]) for v in names])
                if m.sum() < 400: continue
                r = {v: hm.resid(A[(v, k)][s], z[s], m)[0] for v in names}; li = [hm.resid(I[h][s], z[s], m)[0] for h in (HRS if k == 2 else HRS[k:k + 1])]; g = np.logical_and.reduce([np.isfinite(x) for x in (*r.values(), *li)]); X = np.stack([np.ones(g.sum()), *(x[g] for x in li)], 1); ad = {v: x[g] - X @ np.linalg.lstsq(X, x[g], rcond=None)[0] for v, x in r.items()}; bf = uniform_filter(g.astype(float), 10); hp = {v: x - uniform_filter(np.where(g, np.nan_to_num(x), 0), 10) / np.maximum(bf, 1e-6) for v, x in r.items()}; g5 = g & (bf > .5); d[f"n_{k}"] = int(g.sum())
                for v in VER: d[f"m_{v}_{k}"] = float(A[(v, k)][s][m].mean()); d[f"sun_{v}_{k}"] = cc(r[v][g], li[0][g]); [d.update({f"{v}_{u}_{k}_z": cc(r[v][g], r[u][g]), f"{v}_{u}_{k}_a": cc(ad[v], ad[u]), f"{v}_{u}_{k}_5": cc(hp[v][g5], hp[u][g5])}) for u in HV]
                for u in HV: d[f"m_{u}_{k}"] = float(A[(u, k)][s][m].mean())
                if k < 2 and 8 < a and a + 208 < sj.NR and 8 < o and o + 208 < sj.NC:
                    for u in HV:
                        for dy in range(-3, 4):
                            for dx in range(-3, 4): x = A[(u, k)][a + dy:a + 200 + dy, o + dx:o + 200 + dx]; e = g & np.isfinite(x); y = hm.resid(x, z[s], e)[0]; e &= np.isfinite(y); sh.append((k, u, dy, dx, cc(y[e], r["V1.3"][e])))
                if k == 0 and (s_ := A[("fix", 1)][s]) is not None:                                                        # does 08:00 fit GK2A at 08:00 better than GK2A at 10:30?
                    y = hm.resid(s_, z[s], m)[0]; e = g & np.isfinite(y); d["cross"] = cc(r["V1.3"][e], y[e]); d["same"] = cc(r["V1.3"][e], r["fix"][e])
            if len(d) > 2: R.append(d)
    D = pd.DataFrame(R); gr = (D.lat // 2 * 1000 + D.lon // 2).to_numpy()
    def bt(x): u = pd.DataFrame(dict(x=np.asarray(x, float), g=gr)).dropna().groupby("g").x.agg(["sum", "count"]); ix = rng.integers(0, len(u), (10000, len(u))); b = u["sum"].to_numpy()[ix].sum(1) / u["count"].to_numpy()[ix].sum(1); return float(np.nanmean(x)), *map(float, np.quantile(b, [.025, .975])), int((np.asarray(x) > 0).sum()), int(np.isfinite(np.asarray(x, float)).sum())
    fm = lambda x: f"{x[0]:+.3f}（{x[1]:+.3f}〜{x[2]:+.3f}）、正 {x[3]}/{x[4]}"; HN = ("8:00", "10:30", "8:00−10:30"); MN = {"a": "標高と日当たりをそろえた差（主）", "z": "同じ標高での差", "5": "約5 kmより細かい部分"}; UN = {"fix": "一定の高さ（主）", "kiri": "V1.3の雲頂高度"}  # noqa: E731
    m8, m10, dd = (bt(D[f"V1.3_fix_{k}_a"]) for k in (0, 1, 2)); pas = m8[1] > 0 and m8[3] >= .8 * m8[4]; same = m8[0] >= .8 * m10[0]; X = pd.DataFrame(sh, columns="k u dy dx r".split()).groupby(["k", "u", "dy", "dx"]).r.mean(); of = offs(); mm_ = [Path(f).stem[2:] for f in sorted(glob.glob("gy/**/t_*.npz", recursive=True))]; pos = {h: np.array([of(m, h) for m in mm_]) for h in HRS}
    md = ["# 8時の地図の検証：GK2A（2023年8月〜2026年10月、5〜10月）", "", "手順：docs/SLOPE_GK2A_PLAN.md", "", f"区画 {len(D)}、画素あたりの共通の観測（中央値）8:00 {np.median(S['N'][0]):.0f}回、10:30 {np.median(S['N'][1]):.0f}回、両方 {np.median(S['N2']):.0f}回", "", "GK2Aの地上位置のずれ（月ごとの範囲、500 m格子の画素）：" + "、".join(f"{HN[i]} 南北 {pos[h][:, 0].min():+.2f}〜{pos[h][:, 0].max():+.2f}・東西 {pos[h][:, 1].min():+.2f}〜{pos[h][:, 1].max():+.2f}" for i, h in enumerate(HRS)) + "（月と時刻ごとに補正済み）", "", "## V1.3との相関", "", "|指標|GK2Aの雲の高さ|8:00|10:30|8:00−10:30|", "|---|---|---|---|---|"] + [f"|{MN[e]}|{UN[u]}|" + "|".join(fm(bt(D[f"V1.3_{u}_{k}_{e}"])) for k in (0, 1, 2)) + "|" for e in ("a", "z", "5") for u in HV]
    md += ["", "## V1.3−V1.2（一定の高さ）", "", "|指標|8:00|10:30|", "|---|---|---|"] + [f"|{MN[e]}|" + "|".join(fm(bt(D[f"V1.3_fix_{k}_{e}"] - D[f"V1.2_fix_{k}_{e}"])) for k in (0, 1)) + "|" for e in ("a", "z", "5")] + ["", "## 補助", "", "|時刻|V1.3の頻度|GK2Aの頻度（一定の高さ）|V1.3と日当たりの相関|最もよく合う位置（一定の高さ）|（V1.3の雲頂高度）|", "|---|---:|---:|---:|---|---|"] + [f"|{HN[k]}|{100 * D[f'm_V1.3_{k}'].mean():.1f}%|{100 * D[f'm_fix_{k}'].mean():.1f}%|{D[f'sun_V1.3_{k}'].mean():+.3f}|" + "|".join(f"{tuple(int(i) for i in X[(k, u)].idxmax())}（{X[(k, u)][(0, 0)]:.3f}→{X[(k, u)].max():.3f}）" for u in HV) + "|" for k in (0, 1)] + ["", f"V1.3の8:00と、GK2Aの8:00・10:30との相関：{D.same.mean():.3f}・{D.cross.mean():.3f}（差 {fm(bt(D.same - D.cross))}）", "", "## 判定", "", f"1. 8:00：下限が0より上かつ8割以上の区画で正 → {'満たす' if pas else '満たさない'}。10:30の8割以上（{m8[0]:.3f} / {m10[0]:.3f} = {m8[0] / m10[0]:.2f}）→ {'満たす' if same else '満たさない'}", f"2. 8時だけの特徴：{'満たす' if dd[1] > 0 else '満たさない'}", "", f"→ **{'8時の地図も、10時30分と同じ程度に雲の場所を表している' if pas and same else '8時の地図は雲の場所を表しているが、10時30分より弱い' if pas else '8時の地図は確かめられない'}。{'8時だけの特徴も本物' if dd[1] > 0 else '8時だけの特徴は確かめられない'}。**"]
    Path("res").mkdir(exist_ok=True); D.round(4).to_csv("res/gk2a_cells.csv", index=False); X.round(4).to_csv("res/gk2a_shift.csv"); [Path("res/position.csv").write_bytes(Path(f).read_bytes()) for f in glob.glob("gy/**/position.csv", recursive=True)]; Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md)); low = D.sort_values("V1.3_fix_0_a")[["lat", "lon", "n_0", "V1.3_fix_0_a", "V1.3_fix_1_a"]].head(8); print("OUT lowest cells"); print(low.round(3).to_string(index=False))


if __name__ == "__main__": {"fetch": lambda: fetch(sys.argv[2]), "classify": classify, "count": lambda: count(sys.argv[2]), "score": score}[sys.argv[1]]()
