"""Height at which cloud cuts a mountain slope, read from fixed cameras, against RealFog v1.1 at the same hours (docs/CLOUDLINE_PLAN.md)."""
import glob, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
POS = {int(k): tuple(v) for f in glob.glob("campos/**/campos.json", recursive=True)[:1] for k, v in json.load(open(f)).items()}           # map marks of the cameras, from the artifact parkcam-pos (not in Git)
if 98 in POS: POS[83] = POS[98]                                                                  # the older camera of the same building at Murodo (docs/REALFOG27_PLAN.md)
if 58 in POS: POS[1058] = POS[58]                                                                # the same camera in 2011-2014, with an older lens
VIEW = {83: (72, 1250, 1500), 98: (92, 1400, 1500), 97: (310, 1900, 1500), 92: (321, 3000, 1800), 100: (168, 1850, 1500), 99: (52, 3800, 2000), 68: (305, 1900, 1500), 80: (178, 7800, 2500), 93: (10, 2800, 2800), 74: (331, 8000, 4500), 60: (331, 1200, 2000), 58: (356, 4000, 3000), 59: (111, 1500, 2200), 101: (143, 2000, 2700)}                 # direction, distance to the middle of the slope, radius (m)


def testslots():
    """UTC times of the test photographs: May-October 2023-2026, every third day, 6-18 h (9-15 h in September and October)."""
    return [t for t in (d + pd.Timedelta(hours=h - 9) for d in pd.date_range("2023-05-01", "2026-10-31") if d.day % 3 == 1 and 5 <= d.month <= 10 for h in ((6, 9, 12, 15, 18) if d.month <= 8 else (9, 12, 15)))]


TWELVE = (58, 99, 100); FIFTEEN = (98, 97, 92)
KEEP83 = {*(f"2010-{m:02d}" for m in range(7, 11)), *(f"{y}-{m:02d}" for y in (2012, 2013) for m in range(5, 11))}                # months in which camera 83 looked the same way


def slots27():
    """UTC times of the photographs of camera 83 (Murodo) in the months of KEEP83."""
    return [t for t in (d + pd.Timedelta(hours=h - 9) for d in pd.date_range("2010-07-01", "2013-10-31") if d.day % 3 == 1 and d.strftime("%Y-%m") in KEEP83 for h in ((6, 9, 12, 15, 18) if d.month <= 8 else (9, 12, 15)))]


def slots15():
    """UTC times of the photographs of Tateyama and Hiuchi (2015-2018) and Hiuchigatake (2024-2026), May-October."""
    return [t for t in slots() if t.year != 2023 and 5 <= (t + pd.Timedelta("9h")).month <= 10]


def slots12():
    """UTC times of the photographs of the twelfth stage: May-October 2014-2018 (Daisen, Hiruzen) and all of 2011-2014 (Aso)."""
    return [d + pd.Timedelta(hours=h - 9) for d in pd.date_range("2011-01-01", "2018-10-31") if d.day % 3 == 1 and (d.year <= 2014 or 5 <= d.month <= 10) for h in ((6, 9, 12, 15, 18) if 5 <= d.month <= 8 else (9, 12, 15))]


def slots():
    """UTC times of the photographs: every third day, 9, 12, 15 h JST, and 6, 18 h in May-August."""
    o = []
    for y in (*range(2015, 2019), *range(2023, 2027)):
        for d in pd.date_range(f"{y}-01-01", f"{y}-12-31"):
            if d.day % 3 == 1: o += [d + pd.Timedelta(hours=h - 9) for h in ((6, 9, 12, 15, 18) if 5 <= d.month <= 8 else (9, 12, 15))]
    return [t for t in o if t < pd.Timestamp("2026-12-23")]


def model(part, n, which="kyushu"):
    """RealFog v1.1 (frozen) hour by hour at the 500 m land pixels around the four slopes."""
    import joblib, realfog as r, realfog_fit2 as r2, xarray as xr
    from realfog6 import ramp, lo, si
    A = pd.read_pickle(G1("land/**/jp.pkl")); L = []
    for no, (la, lo_) in POS.items():
        if no not in VIEW or (no == 83) != (which == "murodo") or which != "murodo" and (no not in FIFTEEN if which == "fifteen" else no in FIFTEEN or (no not in TWELVE if which == "twelve" else no in (99, 100) or (no in TEST) != (which == "test"))): continue
        a, d, R = VIEW[no]; y, x = la + d * np.cos(np.radians(a)) / 111200, lo_ + d * np.sin(np.radians(a)) / (111320 * np.cos(np.radians(la))); L.append(A[np.hypot((A.la - y) * 111200, (A.lo - x) * 111320 * np.cos(np.radians(la))) <= R].assign(no=no))
    G = pd.concat(L, ignore_index=True); M, Q = joblib.load("frozen/models.joblib"), joblib.load("frozen/dry.joblib"); ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); la, lon = ds.latitude.values, ds.longitude.values; lv = [list(ds.level.values).index(v) for v in r.LV]; I, J = np.flatnonzero((la >= G.la.min() - .6) & (la <= G.la.max() + .6)), np.flatnonzero((lon >= G.lo.min() - .6) & (lon <= G.lo.max() + .6)); bi, bj = slice(I[0], I[-1] + 1), slice(J[0], J[-1] + 1); la, lon = la[bi], lon[bj]; y, x = (la[0] - G.la.to_numpy()) * 4, (G.lo.to_numpy() - lon[0]) * 4; i, j = np.floor(y).astype(int), np.floor(x).astype(int); fy, fx = y - i, x - j; nc = len(lon); ix = [i * nc + j, i * nc + j + 1, (i + 1) * nc + j, (i + 1) * nc + j + 1]; W = [(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx]; z = G.z.to_numpy(float); K = G[[f"k{v}" for v in range(18)]].to_numpy(np.float32); T = {"test": testslots, "twelve": slots12, "fifteen": slots15, "murodo": slots27}.get(which, slots)()[int(part)::int(n)]; V = [*((k, v, 0) for k, v in r.SL.items()), *((k, v, 1) for k, v in r.PL.items())]; pool = ThreadPoolExecutor(8); t0 = time.time(); O, D2, RN, TT = [], [], [], []
    def rd(a):
        t, (k, v, pl) = a
        for u in range(4):
            try: q = np.asarray(ds[v].sel(time=np.datetime64(t)).values, np.float32); return (q[lv][:, bi, bj].copy() if pl else q[bi, bj].copy())
            except Exception as e: err = e; time.sleep(3)  # noqa: BLE001
        print("OUT ERAFAIL", t, k, str(err)[:60]); return None
    for c, t in enumerate(T):
        R = list(pool.map(rd, [(t, v) for v in V]))
        if any(q is None for q in R): continue
        Y = {}
        for (k, _, _), q in zip(V, R): q = np.nan_to_num(q, nan=9e3 if k == "cbh" else 0); q = q.reshape(-1, q.shape[-2] * q.shape[-1]); o = sum(q[:, a] * w for a, w in zip(ix, W)); Y["e_" + k] = o.T if o.shape[0] > 1 else o[0]
        f = r2.era(Y, z); D = pd.DataFrame({k: np.asarray(v, np.float32) for k, v in f.items()}); D["elev"], D["above"], D["pos"] = G.elev.to_numpy(), G.above.to_numpy(), G.pos.to_numpy(); D["lift"], D["rise"] = r2.wind(D.u.to_numpy(float), D.v.to_numpy(float), K[:, :16], K[:, 16], K[:, 17], z); g = si(lo(r2.ens(M, D)) + ramp(z, "c")); O.append(g.astype(np.float32)); D2.append(np.minimum(r2.ens(Q, D), g).astype(np.float32)); TT.append(np.datetime64(t, "s")); RN.append(np.stack([D.rain, D.u, D.v, D.lclz * 1000 + z, D.cbz * 1000 + z], 1).astype(np.float32))
        if c % 20 == 0: print("TIME", c, len(T), "%.0f s" % (time.time() - t0), flush=True)
    Path("cm").mkdir(exist_ok=True); np.savez_compressed(f"cm/m_{int(part):02d}.npz", t=np.array(TT), fog=np.stack(O), dry=np.stack(D2), met=np.stack(RN), no=G.no.to_numpy(), z=z, la=G.la.to_numpy(), lo=G.lo.to_numpy()); print("OUT part", part, "times", len(TT), "of", len(T), "pixels", G.no.value_counts().to_dict(), "%.0f s" % (time.time() - t0))



# ---- geometry -------------------------------------------------------------------------------------------------
POSE = {60: (400, 150, 330.3, 9.1, 2.7, 1.40), 58: (0, 400, 356.2, 4.1, .3, 1.08), 59: (100, 0, 111.0, 15.4, 1.5, .77), 101: (0, 200, 142.9, 1.1, -4.7, .98)}     # camera offset east, north (m) from the map mark; yaw, pitch, roll; focal length in image widths
TEST = (68, 80, 74, 93, 117, 126, 99, 100, 98, 97, 92, 83)
POSE.update({83: (-500, 0, 75.4, 6.0, -1.4, 1.99), 98: (-500, 0, 92.4, 6.2, -3.4, .97), 97: (0, 0, 303.7, -1.4, -.4, .86), 92: (-100, 200, 321.2, -4.2, 0., .83), 1058: (0, 200, 356.5, 4.9, -1.0, 1.42), 99: (0, 0, 45.6, 6.1, -1.5, .91), 100: (-200, 100, 165.9, 13.3, 1.3, 1.54), 93: (300, 300, 6.8, 11.8, -3.2, .99), 74: (0, 0, 330.0, 1.2, 4.1, 1.80), 68: (-100, 100, 304.6, 12.9, 1.6, .72), 80: (0, -400, 178.6, 1.0, .5, .77)})                                                                 # test mountains in Honshu (docs/REALFOG8_PLAN.md), May-October only
SEC = {83: (5, 160, 310, 474), 98: (2, 150, 290, 425), 97: (97, 200, 290, 398), 92: (20, 120, 190, 283), 1058: (130, 215, 320, 478), 99: (70, 170, 272, 400), 100: (2, 165, 325, 478), 93: (2, 165, 330, 478), 74: (48, 220, 345, 478), 68: (8, 165, 275, 420), 80: (115, 215, 268, 305), 60: (30, 150, 260, 415), 58: (66, 215, 320, 478), 59: (96, 250, 365, 478), 101: (22, 160, 270, 400)}        # columns (image 480 wide) that part left, middle, right
ZON = {83: (900, 2550, 3000), 98: (900, 2600, 3000), 97: (1300, 2200, 2450), 92: (2000, 1700, 2350), 1058: (2500, 1000, 1400), 99: (2000, 650, 1200), 100: (900, 950, 1700), 93: (800, 1850, 3150), 74: (3000, 400, 1700), 68: (700, 950, 1450), 80: (5000, 1150, 1850), 60: (700, 1100, 1550), 58: (1500, 700, 1450), 59: (550, 1300, 1650), 101: (700, 1100, 1750)}                 # nearest distance, lowest and highest elevation used (m)
MASK = {83: [(5, 142), (40, 129), (80, 116), (110, 112), (143, 102), (170, 109), (200, 115), (262, 117), (300, 112), (325, 100), (345, 83), (370, 69), (400, 49), (430, 46), (474, 40), (474, 190), (370, 199), (262, 201), (143, 205), (5, 212)], 98: [(0, 152), (45, 143), (105, 151), (170, 128), (200, 121), (240, 111), (290, 106), (318, 98), (338, 93), (360, 100), (390, 112), (425, 133), (425, 165), (330, 180), (250, 195), (130, 198), (0, 200)], 97: [(97, 150), (115, 143), (125, 143), (140, 153), (170, 137), (190, 124), (210, 121), (235, 125), (255, 118), (290, 105), (315, 97), (335, 97), (355, 104), (385, 115), (398, 116), (398, 130), (350, 127), (310, 126), (270, 130), (230, 139), (190, 147), (150, 160), (135, 165), (100, 165)], 92: [(20, 88), (50, 73), (65, 69), (115, 62), (135, 49), (150, 39), (172, 36), (190, 40), (205, 37), (235, 34), (255, 42), (275, 54), (283, 58), (270, 66), (250, 70), (225, 78), (205, 84), (195, 92), (20, 94)], 1058: [(130, 150), (162, 110), (230, 106), (320, 112), (478, 164), (478, 180), (240, 172), (200, 158)], 99: [(60, 160), (165, 158), (205, 158), (272, 178), (308, 170), (420, 198), (470, 208), (470, 212), (60, 212)], 100: [(0, 88), (140, 98), (200, 88), (290, 80), (478, 178), (478, 220), (335, 205), (310, 205), (215, 205), (110, 200), (95, 180), (50, 168), (0, 165)], 93: [(0, 35), (100, 45), (165, 62), (215, 55), (370, 60), (400, 40), (460, 3), (479, 2), (479, 60), (440, 75), (400, 82), (385, 80), (365, 82), (335, 105), (290, 105), (275, 125), (240, 112), (225, 112), (200, 130), (165, 135), (130, 118), (100, 118), (60, 95), (0, 70)], 74: [(48, 70), (90, 45), (140, 30), (180, 52), (240, 58), (290, 74), (380, 70), (478, 104), (478, 124), (440, 126), (370, 132), (300, 134), (245, 138), (215, 113), (185, 96), (150, 101), (110, 96), (60, 79)], 68: [(8, 150), (130, 140), (200, 120), (235, 120), (330, 150), (420, 165), (420, 178), (300, 184), (240, 184), (8, 186)], 80: [(115, 126), (135, 102), (175, 95), (230, 105), (245, 92), (290, 104), (305, 112), (305, 119), (240, 121), (180, 120), (150, 119)], 60: [(28, 85), (28, 62), (60, 55), (180, 55), (270, 115), (415, 125), (415, 185), (255, 185), (250, 150), (100, 90)], 58: [(66, 60), (478, 60), (478, 148), (66, 148)], 59: [(96, 120), (478, 120), (478, 192), (300, 190), (96, 184)], 101: [(22, 45), (400, 45), (400, 122), (400, 150), (300, 158), (22, 162)]}  # part of the photograph without foreground (480 wide)
CAMZ = {60: 995, 58: 640, 59: 1205, 101: 1032}


def elevation(no, W, H):
    """Elevation (m) and distance (m) of the terrain in every pixel of a photograph W x H."""
    import math
    from scipy.ndimage import map_coordinates
    d = np.load(G1(f"**/dem{ {1058: 58, 83: 98}.get(no, no)}.npz")); Z = np.where(d["z"] == -9999, 0, d["z"] / 10.).astype(float); x0, y0 = int(d["x0"]) * 256, int(d["y0"]) * 256; la0, lo0 = POS[no]; Q = 2 ** 14 * 256; R = np.concatenate([np.arange(120, 3000, 10.), np.arange(3000, 9000, 15.), np.arange(9000, 14000, 40.)])
    def at(E, N): la = la0 + N / 111200; lo = lo0 + E / (111320 * math.cos(math.radians(la0))); return map_coordinates(Z, [(1 - np.arcsinh(np.tan(np.radians(la))) / np.pi) / 2 * Q - y0 - .5, (lo + 180) / 360 * Q - x0 - .5], order=1, mode="constant", cval=0)
    de, dn, yaw, pit, rol, f = POSE[no]; az = np.arange(yaw - 60, yaw + 60, .04); zc = float(at(np.array([de]), np.array([dn]))[0]) + 6; a = np.radians(az)[:, None]; zz = at(de + R * np.sin(a), dn + R * np.cos(a)); cum = np.maximum.accumulate(np.degrees(np.arctan2(zz - zc - R ** 2 / (2 * 6371000) * .87, R)), 1)
    x, y = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5); u, v = (x - W / 2) / W, -(y - H / 2) / W; c, s = math.cos(math.radians(rol)), math.sin(math.radians(rol)); u, v = c * u - s * v, s * u + c * v; cp, sp = math.cos(math.radians(pit)), math.sin(math.radians(pit)); Y, V = f * cp - v * sp, f * sp + v * cp; A = np.degrees(np.arctan2(u, Y)) + yaw; E = np.degrees(np.arctan2(V, np.hypot(u, Y))); i = np.clip(np.round((A - az[0]) / .04).astype(int), 0, len(az) - 1); k = np.empty(i.shape, int)
    for q in np.unique(i): m = i == q; k[m] = np.searchsorted(cum[q], E[m])
    ok = k < len(R); k = np.minimum(k, len(R) - 1); return np.where(ok, zz[i, k], np.nan), np.where(ok, R[k], np.nan)


def patches(no, W, H):
    """Label of the patch (sector * 100 + elevation band of 50 m) in every pixel, 0 outside."""
    from PIL import Image, ImageDraw
    z, d = elevation(no, W, H); q = W / 480; im = Image.new("L", (W, H)); ImageDraw.Draw(im).polygon([(a * q, b * q) for a, b in MASK[no]], fill=1); m = (np.asarray(im) > 0) & np.isfinite(z); r, a, b = ZON[no]; m &= (d > r) & (z >= a) & (z < b); x = np.arange(W)[None] / q; s = np.digitize(np.broadcast_to(x, (H, W)), SEC[no]); m &= (s >= 1) & (s <= 3); L = np.where(m, s * 100 + np.nan_to_num(z // 50, nan=0), 0).astype(int); u, n = np.unique(L, return_counts=True); L[np.isin(L, u[n < 200 * (W / 960) ** 2])] = 0; return L, z


# ---- photographs ----------------------------------------------------------------------------------------------
def hp(a):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(a, .8) - gaussian_filter(a, 3.5)


def load(no):
    """Grey photographs (960 wide) of the usual shape, time, brightness."""
    from PIL import Image
    F = sorted(glob.glob(f"im/**/{no}/*.jpg", recursive=True) or glob.glob("im/**/*.jpg", recursive=True)); T, A = [], []
    if no in TEST: F = [f for f in F if 5 <= int(Path(f).stem[4:6]) <= 10]
    if no == 83: F = [f for f in F if f"{Path(f).stem[:4]}-{Path(f).stem[4:6]}" in KEEP83]
    for f in F:
        a = np.asarray(Image.open(f).convert("L")); T.append(pd.to_datetime(Path(f).stem, format="%Y%m%d%H%M")); A.append(a)
    h = pd.Series([a.shape[0] for a in A]).mode()[0]; k = [i for i, a in enumerate(A) if a.shape[0] == h]; print("OUT", no, "photographs", len(A), "usual shape", len(k), (960, h))
    if no == 59:                                                                                    # scaffolding in front of the camera in spring 2026: strong level edges in the upper part
        e = [i for i in k if abs(np.diff(A[i][:170].astype(np.float32), axis=0)).mean(1).max() > 8]; print("OUT scaffolding", len(e), pd.Series([str(T[i])[:7] for i in e]).value_counts().sort_index().to_dict()); k = [i for i in k if i not in set(e)]
    return [F[i] for i in k], pd.DatetimeIndex([T[i] for i in k]), np.stack([A[i] for i in k])


REF = {83: "2013-09", 98: "2015-08", 97: "2015-08", 92: "2025-08", 1058: "2012-10", 99: "2015-06", 100: "2016-06", 93: "2024-10", 74: "2023-10", 68: "2026-05", 80: "2026-08", 60: "2026-11", 58: "2026-11", 59: "2026-11", 101: "2018-11"}; BOX = {83: (0, 25, 480, 215), 98: (0, 80, 480, 205), 97: (90, 85, 410, 175), 92: (10, 20, 300, 105), 1058: (60, 90, 480, 215), 99: (30, 140, 480, 225), 100: (0, 80, 480, 225), 93: (0, 0, 480, 140), 74: (0, 25, 480, 145), 68: (0, 110, 480, 200), 80: (80, 82, 340, 132), 60: (0, 30, 480, 200), 58: (0, 40, 480, 160), 59: (0, 90, 480, 200), 101: (0, 20, 420, 170)}


def likeness(a, FB):
    """Best shift (rows, columns) of picture a against a template given as (conjugate spectrum, window, norm), and its likeness."""
    F, w, nb = FB; x = (a - a.mean()) * w; c = np.fft.irfft2(np.fft.rfft2(x) * F, a.shape); H, W = a.shape; m = 95; c = np.roll(np.roll(c, H // 2, 0), W // 2, 1); q = c[max(H // 2 - m, 0):H // 2 + m, W // 2 - m:W // 2 + m]; y, k = np.unravel_index(q.argmax(), q.shape); return y + max(H // 2 - m, 0) - H // 2, k + W // 2 - m - W // 2, float(q.max() / (np.sqrt((x ** 2).sum()) * nb))


def drift(A, T, no):
    """Shift of every photograph against the pose: first against the month of the pose, then against a template of its calendar month; photographs with little detail take the shift of their neighbours in time."""
    from scipy.ndimage import gaussian_filter
    q = A.shape[2] / 480; mx, my = zip(*MASK[no]); x0, x1 = int(max(min(mx) - 10, 0) * q), int(min(max(mx) + 10, 480) * q); y0, y1 = int(max(min(my) - 12, 0) * q), int((max(my) + 5) * q); n = len(A); g = lambda i, s=(0, 0): gaussian_filter(np.minimum(abs(hp(moved(A[i], s)[y0:y1, x0:x1].astype(np.float32))), 15), 1); w = np.outer(np.hanning(y1 - y0), np.hanning(x1 - x0))  # noqa: E731
    def tem(b): b = (b - b.mean()) * w; return np.conj(np.fft.rfft2(b)), w, np.sqrt((b ** 2).sum())
    M = T.to_period("M"); k = np.flatnonzero(M == pd.Period(REF[no])); e = np.array([g(i).mean() for i in k]); r = tem(np.mean([g(i) for i in k[np.argsort(-e)[:max(4, len(k) // 3)]]], 0)); X = np.array([likeness(g(i), r) for i in range(n)]); first = X.copy(); mon = T.month.to_numpy()
    for m in range(1, 13):
        j = np.flatnonzero(mon == m); c = j[np.argsort(-X[j, 2])[:12]]; c = c[X[c, 2] > .3]
        if len(c) < 4: continue
        t = tem(np.mean([g(i, first[i, :2].astype(int)) for i in c], 0)); X[j] = [likeness(g(i), t) for i in j]
    d = np.array([g(i, X[i, :2].astype(int)).mean() for i in range(n)]); good = (X[:, 2] > .55) & (d > .5 * np.quantile(d, .8)) & (abs(X[:, :2]).max(1) < 80); u = np.argsort(T.to_numpy()); u = u[good[u]]
    for a in range(len(u)):                                                                       # a shift that no clear neighbour shares is not believed
        b = [c for c in range(max(a - 3, 0), min(a + 4, len(u))) if c != a]
        if X[u[a], 2] < .7 and min(abs(X[u[a], :2] - X[u[c], :2]).max() for c in b) > 3: good[u[a]] = False
    S = np.zeros((n, 2), int); o = np.argsort(T.to_numpy()); ga = o[good[o]]; pos = np.searchsorted(T[ga].to_numpy(), T.to_numpy()); far = np.zeros(n, bool)
    for i in range(n):
        if good[i]: S[i] = X[i, :2]; continue
        c = [ga[p] for p in (pos[i] - 1, pos[i]) if 0 <= p < len(ga)]; S[i] = X[min(c, key=lambda v: abs((T[v] - T[i]).total_seconds())), :2]; far[i] = min(abs((T[v] - T[i]).days) for v in c) > 45
    keep = np.flatnonzero(~far); z = o[good[o]]; j = np.flatnonzero(np.abs(np.diff(X[z, :2], axis=0)).max(1) > 6); print("OUT jumps", no, [(str(T[z[a + 1]])[:10], *X[z[a + 1], :2].astype(int).tolist()) for a in j][:40]); print("OUT dropped by month", no, pd.Series(T[far].to_period("M").astype(str)).value_counts().sort_index().to_dict()); print("OUT", no, "shift from the photograph itself %d, from neighbours %d, dropped %d; rows %d to %d, columns %d to %d; moved more than 4 pixels %d" % (good.sum(), (~good).sum(), n - len(keep), *np.quantile(S[keep, 0], [0, 1]), *np.quantile(S[keep, 1], [0, 1]), (abs(S[keep]).max(1) > 4).sum()), "kept", str(T[keep].min())[:10], "to", str(T[keep].max())[:10]); drift.flag, drift.like, drift.raw = good, X[:, 2], X[:, :2]; print('OUT likeness of clear photographs', np.quantile(X[good, 2], [.05, .5, .95]).round(2)); return S, keep


def moved(a, s):
    """The photograph put back on the frame of the pose."""
    y, x = s; return np.roll(np.roll(a, -y, 0), -x, 1) if (y or x) else a


def sheets(no):
    """A random 60 photographs of one camera for reading by eye, with small elevation marks and no automatic result."""
    from PIL import Image, ImageDraw
    no = int(no); F, T, A = load(no); S, k = drift(A, T, no); F, T, A, S = [F[i] for i in k], T[k], A[k], S[k]; ok = np.flatnonzero(A[:, ::8, ::8].mean((1, 2)) > 45); W, H = A.shape[2], A.shape[1]; rng = np.random.default_rng(1000 + no); k = rng.permutation(ok)[:60]; L, z = patches(no, W, H); q = W / 480; x0, y0, x1, y1 = [int(v * q) for v in BOX[no]]; w = 640; h = round(w * (y1 - y0) / (x1 - x0)); c = w / (x1 - x0); Path("sh").mkdir(exist_ok=True); X = [int((SEC[no][i] + SEC[no][i + 1]) / 2 * q) for i in range(3)]; G = []
    for v in X:
        col = np.where(L[:, v] > 0, z[:, v], np.nan); G.append([(e, int(np.nanargmin(abs(col - e)))) for e in range(700, 3200, {93: 200, 97: 50}.get(no, 100)) if np.isfinite(col).any() and np.nanmin(abs(col - e)) < 15])
    for p in range(0, 60, 12):
        im = Image.new("RGB", (3 * w, 4 * (h + 4)))
        for j, i in enumerate(k[p:p + 12]):
            t = Image.open(F[i]).convert("RGB"); t = Image.fromarray(moved(np.asarray(t), S[i])).crop((x0, y0, x1, y1)).resize((w, h), Image.LANCZOS); d = ImageDraw.Draw(t)
            for v, g in zip(X, G):
                for e, y in g: xx, yy = (v - x0) * c, (y - y0) * c; d.line((xx - 5, yy, xx + 5, yy), fill=(255, 255, 0)); d.text((xx + 8, yy - 5), str(e), fill=(255, 255, 0))
            d.text((4, 3), f"#{p + j}", fill=(255, 0, 0)); im.paste(t, (j % 3 * w, j // 3 * (h + 4)))
        im.save(f"sh/{no}_{p // 12}.jpg", quality=86)
    pd.DataFrame(dict(cam=no, id=range(len(k)), time=T[k].strftime("%Y%m%d%H%M"))).to_csv(f"sh/{no}_list.csv", index=False); print("OUT sheets", no, len(k), "daylight", len(ok), "of", len(T))


def read(no):
    """Likeness (rho) and strength (amp) of the fine detail in every patch against clear photographs of the same season and hour."""
    no = int(no); F, T, A = load(no); S, k = drift(A, T, no); k_ = k; T, A, S, fl = T[k], A[k], S[k], drift.flag[k]; n, H, W = A.shape; L, z = patches(no, W, H); ids = np.unique(L[L > 0]); pix = [np.flatnonzero(L.ravel() == u) for u in ids]; al = np.concatenate(pix); sp = np.cumsum([0, *map(len, pix)])[:-1]; Q = np.empty((n, len(al)), np.float32)
    for i in range(n): Q[i] = hp(moved(A[i], S[i]).astype(np.float32)).ravel()[al]
    npx = np.array([len(p) for p in pix]); br = A[:, ::8, ::8].mean((1, 2)); mon, hr, day = T.month.to_numpy(), T.hour.to_numpy(), T.to_numpy().astype("datetime64[h]").astype(int) / 24; en = lambda q: np.sqrt(np.maximum(np.add.reduceat(q ** 2, sp, -1), 1e-6)); E = en(Q); r = E / np.sqrt(npx); full = np.nanpercentile(r[br > 60], 85, axis=0); clear = np.minimum(r / full, 1).mean(1); own = np.flatnonzero(fl); like, raw = drift.like[k_], drift.raw[k_].astype(int)
    def refs(i): d = abs((mon[own] - mon[i] + 6) % 12 - 6); c = own[(d <= 1) & (abs(hr[own] - hr[i]) <= 3) & (abs(day[own] - day[i]) >= .9)]; return c[np.argsort(-clear[c])[:14]]
    def rhos(q, c): return np.sort(np.add.reduceat(Q[c] * q, sp, 1) / (E[c] * en(q)), 0)[-3:].mean(0)
    rho, amp = np.full((n, len(ids)), np.nan, np.float32), np.full((n, len(ids)), np.nan, np.float32); nref, new = np.zeros(n, int), S.copy(); moved_ = 0
    for i in range(n):
        c = refs(i); nref[i] = len(c)
        if len(c) < 4: continue
        q0 = Q[i]; b0 = rhos(q0, c); w = npx / npx.sum()
        if not fl[i] or like[i] < .7:                                                              # try the photograph's own shift, those of the same days, and none: the one at which most of the slope matches
            near = np.flatnonzero((abs(day - day[i]) <= 3.2) & (like > .4)); C = {tuple(raw[i]), (0, 0), *map(tuple, raw[near])} - {tuple(S[i])}; best = (np.maximum(b0, 0) @ w + .05, q0, b0, S[i])
            for u in C:
                if max(map(abs, u)) > 94: continue
                q = hp(moved(A[i], u).astype(np.float32)).ravel()[al]; b_ = rhos(q, c); v = np.maximum(b_, 0) @ w
                if v > best[0]: best = (v, q, b_, np.array(u))
            moved_ += int((best[3] != S[i]).any()); q0, b0, new[i] = best[1], best[2], best[3]
        rho[i] = b0; amp[i] = en(q0) / np.sqrt(npx) / np.median(r[c], 0)
    print("OUT", no, "photographs given another shift because the slope matches better there:", moved_)
    Path("rd").mkdir(exist_ok=True); np.savez_compressed(f"rd/{no}.npz", t=T.to_numpy().astype("datetime64[m]"), ids=ids, npx=npx, rho=rho, amp=amp, bright=br, clear=clear, nref=nref, shift=new, own=fl, like=drift.like[k_], raw=drift.raw[k_]); print("OUT read", no, "photographs", n, "patches", len(ids), "median rho", np.nanmedian(rho).round(3), "amp", np.nanmedian(amp).round(3), "bright<45", int((br < 45).sum()))



def truth():
    """Readings by eye -> hidden (1) or seen (0) per patch; 25 m around the cloud edge is left out."""
    L = pd.read_csv("data/cloudline_labels.csv"); o = []
    for r in L.itertuples():
        for s, v in ((1, r.left), (2, r.middle), (3, r.right)):
            if pd.notna(v): o.append((r.cam, r.id, pd.to_datetime(str(r.time), format="%Y%m%d%H%M"), s, float(v)))
    return pd.DataFrame(o, columns=["cam", "id", "t", "sec", "base"])


def long(no):
    x = np.load(G1(f"**/{no}.npz")); n, m = x["rho"].shape; D = pd.DataFrame(dict(cam=no, t=np.repeat(x["t"], m), pid=np.tile(x["ids"], n), rho=x["rho"].ravel(), amp=x["amp"].ravel(), bright=np.repeat(x["bright"], m))); D["t"] = D.t.astype("datetime64[ns]"); D["sec"], D["h"] = D.pid // 100, (D.pid % 100) * 50 + 25; return D


FEAT = ["rho", "lamp"]


def calib(cams="60"):
    """The rule for 'hidden' from the even-numbered readings, checked on the odd-numbered ones."""
    import joblib
    from sklearn.linear_model import LogisticRegression
    Y = truth(); C = [int(c) for c in cams.split(",")]; D = pd.concat([long(c) for c in C], ignore_index=True); D["lamp"] = np.log(np.clip(D.amp, .02, 3)); M = D.merge(Y, on=["cam", "t", "sec"]); M["y"] = np.where(M.base == 0, 1, np.where(M.base == 9999, 0, (M.h > M.base).astype(int))); M["ok"] = (M.base.isin([0, 9999])) | (abs(M.h - M.base) > 25); M = M[M.rho.notna()]; tr = M[(M.id % 2 == 0) & M.ok & ~M.cam.isin((*TEST, 1058))]; f = LogisticRegression(C=10).fit(tr[FEAT], tr.y); print("OUT rule: hidden if", dict(zip(FEAT, f.coef_[0].round(2))), "constant %.2f" % f.intercept_[0], "patches", len(tr)); D["p"] = np.nan; k = D.rho.notna(); D.loc[k, "p"] = f.predict_proba(D.loc[k, FEAT])[:, 1]; M["p"] = f.predict_proba(M[FEAT])[:, 1]
    def edge(g): h, q = g.h.to_numpy(), (g.p > .5).to_numpy(); c = np.r_[h - 25, h.max() + 25]; e = [((q & (h < a)) | (~q & (h > a))).sum() for a in c]; a = c[int(np.argmin(e))]; return 0. if a <= h.min() - 25 else 9999. if a >= h.max() + 25 else a
    for c in C:
        for nm, m in ((("all readings, rule from Kyushu", M.id >= 0),) if c in (*TEST, 1058) else (("fitted half", M.id % 2 == 0), ("checked half", M.id % 2 == 1))):
            g = M[m & M.ok & (M.cam == c)]; q = g.p > .5; a = (q == g.y).mean(); po = a; pe = q.mean() * g.y.mean() + (1 - q.mean()) * (1 - g.y.mean()); e = M[m & (M.cam == c)].groupby(["id", "sec"]).apply(lambda x: pd.Series(dict(auto=edge(x), eye=x.base.iloc[0], lo=x.h.min() - 25, hi=x.h.max() + 25))); cl = lambda v: np.clip(np.where(v == 0, e.lo, np.where(v == 9999, e.hi, v)), e.lo, e.hi); d = abs(cl(e.auto) - cl(e.eye)); part = (e.eye > e.lo) & (e.eye < e.hi); print("OUT", c, nm, "patches", len(g), "hidden by eye %.3f auto %.3f" % (g.y.mean(), q.mean()), "agreement %.3f kappa %.3f" % (a, (po - pe) / (1 - pe)), "| cloud edge: photographs x sectors", len(e), "median difference %.0f m, 90%% %.0f m" % (d.median(), d.quantile(.9)), "| where the edge is on the slope (n %d) median %.0f m" % (part.sum(), d[part].median() if part.any() else np.nan))
        w = M[M.ok & (M.cam == c) & ((M.p > .5) != M.y)]; print("OUT wrong", c, w.groupby("id").size().to_dict())
    Path("cb").mkdir(exist_ok=True); joblib.dump(f, "cb/rule.joblib"); D.to_pickle("cb/patches.pkl"); return D, M



def matched():
    """Patches joined with RealFog v1.1 at the same hour: elevation-weighted mean (sd 50 m) of the land pixels around the slope."""
    D = pd.read_pickle(G1("**/patches.pkl")); X = [dict(np.load(f)) for f in sorted(glob.glob("cm/**/m_*.npz", recursive=True))]; t = pd.DatetimeIndex(np.concatenate([x["t"] for x in X])) + pd.Timedelta("9h"); fog, dry, met = (np.concatenate([x[k] for x in X]) for k in ("fog", "dry", "met")); no, z = X[0]["no"], X[0]["z"]; o = []
    for (c, h), g in D.groupby(["cam", "h"]):
        k = np.flatnonzero(no == c); w = np.exp(-.5 * ((z[k] - h) / 50) ** 2); w /= w.sum(); o.append(pd.DataFrame(dict(cam=c, h=h, t0=t, fog=fog[:, k] @ w, dry=dry[:, k] @ w, zm=float(z[k] @ w), rain=np.expm1(met[:, k, 0].mean(1)) / 10, u=met[:, k, 1].mean(1), v=met[:, k, 2].mean(1), lcl=met[:, k, 3].mean(1), cb=met[:, k, 4].mean(1))))
    D["t0"] = D.t.dt.floor("h"); M = D[D.p.notna()].merge(pd.concat(o), on=["cam", "h", "t0"]); M["day"] = M.t0.dt.normalize(); M["hid"] = (M.p > .5).astype(float); print("OUT matched patches", len(M), "photographs", M.groupby("cam").t.nunique().to_dict(), "model elevation minus band (m)", M.assign(q=M.zm - M.h).groupby("cam").q.agg(["min", "max"]).round(0).to_dict("index")); return M


def shape(g):
    """Slope of the share against elevation (points per 100 m), shares at the top two bands and in the middle third."""
    q = g.groupby("pid").agg(h=("h", "first"), hid=("hid", "mean"), fog=("fog", "mean")); hs = np.sort(q.h.unique()); top, mid = hs[-2:], hs[len(hs) // 3:max(len(hs) // 3 + 1, 2 * len(hs) // 3)]; r = {}
    for k in ("hid", "fog"): r[k + "_slope"] = 1e4 * np.polyfit(q.h, q[k], 1)[0]; r[k + "_top"] = 100 * q[k][q.h.isin(top)].mean(); r[k + "_mid"] = 100 * q[k][q.h.isin(mid)].mean()
    return r


def compare(B="1000"):
    """C1-C4 of docs/CLOUDLINE_PLAN.md."""
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score as auc
    from realfog6 import lo, si
    M = matched(); rng = np.random.default_rng(1); B = int(B); ok1, d2, A = [], [], []
    def boot(g, fn, B=B):
        days = g.day.unique(); ix = {d: x for d, x in g.groupby("day").indices.items()}; r = []
        for _ in range(B): r.append(fn(g.iloc[np.concatenate([ix[d] for d in rng.choice(days, len(days))])]))
        return r
    for c, g in M.groupby("cam"):
        s = shape(g); b = pd.DataFrame(boot(g, shape, 300)); ra = s["fog_slope"] / s["hid_slope"]; rb = b.fog_slope / b.hid_slope; ok1.append(.67 <= ra <= 1.5); d2 += [s["fog_top"] - s["hid_top"], s["fog_mid"] - s["hid_mid"]]; A.append(auc(g.hid, g.fog)); print("OUT C1", c, "photographs", g.t.nunique(), "slope per 100 m seen %.2f model %.2f ratio %.2f (%.2f to %.2f)" % (s["hid_slope"], s["fog_slope"], ra, *rb.quantile([.025, .975])), "| C2 top seen %.1f model %.1f, middle seen %.1f model %.1f" % (s["hid_top"], s["fog_top"], s["hid_mid"], s["fog_mid"]), "| C3 AUC %.3f within bands %.3f" % (A[-1], np.mean([auc(x.hid, x.fog) for _, x in g.groupby("h") if 5 < x.hid.sum() < len(x) - 5]))); q = g.groupby("h")[["hid", "fog", "dry"]].mean() * 100; print("OUT profile", c, {int(h): tuple(v) for h, v in zip(q.index, q.round(1).to_numpy().tolist())}); d0 = g[g.rain < .1]; print("OUT no rain", c, "share of photographs %.2f" % (len(d0) / len(g)), {k: round(v, 2) for k, v in shape(d0).items()}); print("OUT season/hour", c, (100 * g.groupby([g.t0.dt.month.between(5, 10).map({True: "May-Oct", False: "Nov-Apr"}), g.t0.dt.hour])[["hid", "fog"]].mean()).round(1).to_dict("index"))
        e = g.groupby("t").agg(hid=("hid", "mean"), fog=("fog", "mean"), lcl=("lcl", "first"), cb=("cb", "first")); print("OUT hour by hour", c, "rank r of the hidden part with RealFog %.2f, lifting level %.2f, ERA5 cloud base %.2f" % tuple(spearmanr(e.hid, e[k])[0] * (1 if k == "fog" else -1) for k in ("fog", "lcl", "cb")))
    print("OUT C1 GATE", int(sum(ok1)), "of", len(ok1), sum(ok1) >= 3, "| C2 GATE mean abs difference %.1f" % np.mean(np.abs(d2)), np.mean(np.abs(d2)) <= 10, "signed %.1f" % np.mean(d2), "| C3 GATE mean AUC %.3f" % np.mean(A), np.mean(A) >= .8)
    for c, g in M.groupby("cam"):
        for a, b_ in ((1, 3), (1, 2), (2, 3)):
            H = sorted(set(g.h[g.sec == a]) & set(g.h[g.sec == b_]))
            if not H: print("OUT C4", c, a, b_, "no common band"); continue
            w = g[g.h.isin(H) & g.sec.isin([a, b_])]; o = {}
            for nm, y, k in (("main", .5, None), ("0.3", .3, None), ("0.7", .7, None), ("no rain", .5, "r")):
                x = w if k is None else w[w.rain < .1]; x = x.assign(q=(x.p > y).astype(float)).pivot_table(index=["day", "t"], columns=["sec", "h"], values="q"); df = pd.concat([x[(a, h)] - x[(b_, h)] for h in H], axis=1).mean(1).dropna(); dd = df.groupby("day").agg(["sum", "count"]).to_numpy(); r = [(lambda z: z[:, 0].sum() / z[:, 1].sum())(dd[rng.integers(0, len(dd), len(dd))]) for _ in range(B)]; o[nm] = (round(100 * df.mean(), 1), *[round(100 * v, 1) for v in np.quantile(r, [.025, .975])])
            same = len({np.sign(v[0]) for v in o.values()}) == 1 and all(v[1] * v[2] > 0 for v in o.values()); print("OUT C4", c, {1: "left", 2: "middle", 3: "right"}[a], "minus", {1: "left", 2: "middle", 3: "right"}[b_], "bands", (int(min(H)), int(max(H))), o, "->", "difference" if same and abs(o["main"][0]) >= 5 else "small but steady" if same else "none shown")
    if sum(ok1) < 3 or np.mean(np.abs(d2)) > 10:
        M["x"] = M.h - M.groupby("cam").h.transform("mean"); f = M[M.cam.isin([60, 101])]; w = 1 / f.groupby("cam").h.transform("size"); from scipy.optimize import minimize; L0 = lo(np.clip(f.fog.to_numpy(float), 1e-4, 1 - 1e-4)); y, x, wt = f.hid.to_numpy(), f.x.to_numpy() / 100, w.to_numpy(); R = minimize(lambda q: -np.sum(wt * (y * np.log(si(L0 + q[0] + q[1] * x) + 1e-9) + (1 - y) * np.log(1 - si(L0 + q[0] + q[1] * x) + 1e-9))), [0, 0], method="Nelder-Mead").x; print("OUT correction from Yakushima and Kuju: a %.2f b %.2f per 100 m" % tuple(R)); M["old"] = M.fog; M["fog"] = si(lo(np.clip(M.fog.to_numpy(float), 1e-4, 1 - 1e-4)) + R[0] + R[1] * M.x.to_numpy() / 100)
        for c, g in M[M.cam.isin([58, 59])].groupby("cam"): s, s0 = shape(g), shape(g.assign(fog=g.old)); print("OUT corrected, checked on", c, {k: round(v, 2) for k, v in s.items()}, "ratio before %.2f after %.2f" % (s0["fog_slope"] / s0["hid_slope"], s["fog_slope"] / s["hid_slope"]), "top/middle error before %.1f %.1f after %.1f %.1f" % (s0["fog_top"] - s0["hid_top"], s0["fog_mid"] - s0["hid_mid"], s["fog_top"] - s["hid_top"], s["fog_mid"] - s["hid_mid"]))
    Path("co").mkdir(exist_ok=True); M.to_pickle("co/matched.pkl")



def after():
    """Checks thought of after the comparison (descriptive, no gate): own elevation of the pixels, years outside the training period, eye readings only, hour of day by season, wind."""
    from sklearn.metrics import roc_auc_score as auc
    M = pd.read_pickle(G1("co/**/matched.pkl")); tr = M.t0.between("2023-08-01", "2025-08-31")
    for c, g in M.groupby("cam"):
        q = g.groupby("pid").agg(h=("h", "first"), z=("zm", "mean"), hid=("hid", "mean"), fog=("fog", "mean")); so, sm = 1e4 * np.polyfit(q.h, q.hid, 1)[0], 1e4 * np.polyfit(q.z, q.fog, 1)[0]; print("OUT after", c, "ratio with the elevation of the pixels themselves %.2f" % (sm / so)); m = g[~tr.loc[g.index]]
        if len(m) and c != 101: s = shape(m); print("OUT after", c, "outside Aug 2023-Aug 2025: photographs", m.t.nunique(), "ratio %.2f top %.1f/%.1f middle %.1f/%.1f AUC %.3f" % (s["fog_slope"] / s["hid_slope"], s["hid_top"], s["fog_top"], s["hid_mid"], s["fog_mid"], auc(m.hid, m.fog)))
        y = g.groupby(g.t0.dt.year)[["hid", "fog"]].mean() * 100; print("OUT after", c, "by year", y.round(1).to_dict("index")); mo = 100 * g.groupby(g.t0.dt.month)[["hid", "fog"]].mean(); print("OUT after", c, "by month", mo.round(0).astype(int).to_dict("list"), "r %.2f" % mo.hid.corr(mo.fog)); f = g.groupby("t").agg(hid=("hid", "mean"), fog=("fog", "mean")); print("OUT after", c, "photographs all hidden %.3f none hidden %.3f partly %.3f" % ((f.hid > .95).mean(), (f.hid < .05).mean(), f.hid.between(.05, .95).mean())); b_ = pd.cut(g.fog, [0, .05, .1, .2, .3, .5, .7, 1]); print("OUT after", c, "seen share by RealFog value", {str(k): (round(100 * v.hid.mean()), len(v)) for k, v in g.groupby(b_)})
    Y = truth(); E = M.merge(Y, on=["cam", "t", "sec"]); E = E[E.base.isin([0, 9999]) | (abs(E.h - E.base) > 25)]; E["eye"] = np.where(E.base == 0, 1, np.where(E.base == 9999, 0, E.h > E.base)).astype(int)
    for c, g in E.groupby("cam"): print("OUT after", c, "eye readings only: photographs", g.t.nunique(), "seen %.1f model %.1f automatic %.1f AUC %.3f" % (100 * g.eye.mean(), 100 * g.fog.mean(), 100 * g.hid.mean(), auc(g.eye, g.fog)))
    g = M[(M.cam == 60) & M.sec.isin([1, 2]) & M.h.between(1275, 1475)]; d = (np.degrees(np.arctan2(-g.u, -g.v)) % 360 // 90).astype(int); w = g.pivot_table(index="t", columns="sec", values="hid"); dd = pd.DataFrame(dict(diff=100 * (w[1] - w[2]), d=d.groupby(g.t).first())); print("OUT after Yakushima left minus middle by wind quarter (0 = from N-E)", dd.groupby("d")["diff"].agg(["mean", "size"]).round(1).to_dict("index")); yy = pd.DataFrame(dict(diff=100 * (w[1] - w[2]), y=g.t0.dt.year.groupby(g.t).first())); print("OUT after Yakushima left minus middle by year", yy.groupby("y")["diff"].mean().round(1).to_dict())



def station():
    """Is 'hidden' in the photographs the same thing as fog at a station? Aso: the Nekodake slope at the height of the Asosan station (1,142 m, about 8 km away; its record ends before the photographs), mean of months and hours. Years with a full record only."""
    from realfog import isd
    M = pd.read_pickle(G1("co/**/matched.pkl")); L = []
    for y in range(2001, 2023):
        x = isd((y, "47821099999"))
        if x is not None: x = x.dropna(subset=["vis"]).drop_duplicates("t"); x["y"] = y; L.append(x)
    S = pd.concat(L); S["j"] = S.t + pd.Timedelta("9h"); S["f"] = (S.vis < 1000).astype(float); S["m"], S["h"] = S.j.dt.month, S.j.dt.hour; S = S[S.h.isin([6, 9, 12, 15, 18])]; ny = S.groupby("y").size(); print("OUT station years", ny.to_dict()); S = S[S.y.isin(ny[ny > 1200].index)]; print("OUT station share by year", (100 * S.groupby("y").f.mean()).round(1).to_dict())
    g = M[(M.cam == 58) & M.h.isin([1125, 1175])].groupby("t0").agg(hid=("hid", "mean"), fog=("fog", "mean"), rain=("rain", "first")).reset_index(); g["m"], g["hr"] = g.t0.dt.month, g.t0.dt.hour; last = S[S.y >= S.y.max() - 9]
    for nm, ms in (("May-Oct", range(5, 11)), ("Nov-Apr", (11, 12, 1, 2, 3, 4))):
        for hr in (6, 9, 12, 15, 18):
            a, b = g[g.m.isin(ms) & (g.hr == hr)], last[last.m.isin(ms) & (last.h == hr)]
            if len(a) > 20: a_, b_ = a.groupby("m"), b[b.m.isin(a.m.unique())].groupby("m"); print("OUT Aso", nm, hr, "h: photographs %.1f (no rain %.1f)" % (100 * a_.hid.mean().mean(), 100 * a[a.rain < .1].groupby("m").hid.mean().mean()), "station, last ten years %.1f" % (100 * b_.f.mean().mean()), "RealFog %.1f" % (100 * a_.fog.mean().mean()), "n", len(a), len(b))
    k = [h for h in (9, 12, 15)]; a, b = g[g.hr.isin(k)], last[last.h.isin(k)]; print("OUT Aso all months 9-15 h: photographs %.1f station %.1f RealFog %.1f" % tuple(100 * v for v in (a.groupby(["m", "hr"]).hid.mean().mean(), b.groupby(["m", "h"]).f.mean().mean(), a.groupby(["m", "hr"]).fog.mean().mean()))); print("OUT Aso by month 9-15 h", {m: tuple(round(100 * v) for v in (a[a.m == m].hid.mean(), b[b.m == m].f.mean(), a[a.m == m].fog.mean())) for m in range(1, 13)})


def haze(M, cut=.35, dist=None):
    """1 in cloud, 0 outside, nan unknown: hidden patches that haze between camera and slope cannot explain (docs/CLOUDLINE_PLAN.md, last part)."""
    M = M.drop(columns=["sigma", "nv", "a", "s", "d", "y"], errors="ignore"); M["d"] = [dist[c][q] for c, q in zip(M.cam, M.pid)]; M["a"] = np.clip(M.amp, .02, 1); M["s"] = -np.log(M.a) / M.d; v = M[M.hid == 0]; far = v.groupby(["cam", "t"]).d.transform("median"); sg = v[v.d >= far].groupby(["cam", "t"]).s.median().rename("sigma"); n = v.groupby(["cam", "t"]).size().rename("nv"); M = M.join(sg, on=["cam", "t"]).join(n, on=["cam", "t"]); left = np.exp(-M.sigma * M.d); return np.where(M.hid == 0, 0., np.where((M.nv >= 2) & (left > cut), 1., np.nan)), M.sigma.to_numpy()


def split_haze():
    from sklearn.metrics import roc_auc_score as auc
    from realfog import isd
    M = pd.read_pickle(G1("co/**/matched.pkl")); dist = {}
    for c in M.cam.unique():
        L, _ = patches(c, 960, 720 if c == 101 else 540); d = elevation(c, 960, 720 if c == 101 else 540)[1]; dist[c] = {u: float(np.median(d[L == u])) / 1000 for u in np.unique(L[L > 0])}; q = pd.Series(dist[c]); print("OUT distance (km)", c, "from %.1f to %.1f" % (q.min(), q.max()), "correlation with elevation %.2f" % np.corrcoef(q.index % 100, q)[0, 1])
    for cut in (.35, .25, .5):
        M["y"], M["sigma"] = haze(M, cut, dist)
        for c, g in M.groupby("cam"):
            k = g[g.y.notna()]; lo_ = g.assign(hid=g.y.fillna(0)); s, a, b_ = shape(k.assign(hid=k.y)), shape(lo_), shape(g); print("OUT split", cut, c, "unknown %.1f%%" % (100 * g.y.isna().mean()), "| known only: slope seen %.2f model %.2f ratio %.2f, top %.1f/%.1f middle %.1f/%.1f AUC %.3f" % (s["hid_slope"], s["fog_slope"], s["fog_slope"] / s["hid_slope"], s["hid_top"], s["fog_top"], s["hid_mid"], s["fog_mid"], auc(k.y, k.fog)), "| bounds top %.1f-%.1f model %.1f, middle %.1f-%.1f model %.1f, slope %.2f-%.2f model %.2f" % (a["hid_top"], b_["hid_top"], b_["fog_top"], a["hid_mid"], b_["hid_mid"], b_["fog_mid"], a["hid_slope"], b_["hid_slope"], b_["fog_slope"]))
            if cut == .35:
                q = g.groupby("h").agg(lo=("y", lambda v: v.fillna(0).mean()), hi=("hid", "mean"), fog=("fog", "mean")) * 100; print("OUT profile (lower, upper, model)", c, {int(h): tuple(v) for h, v in zip(q.index, q.round(1).to_numpy().tolist())}); w = g.assign(se=np.where(g.t0.dt.month.between(5, 10), "May-Oct", "Nov-Apr"), hr=g.t0.dt.hour); q = w.groupby(["se", "hr"]).agg(lo=("y", lambda v: v.fillna(0).mean()), hi=("hid", "mean"), fog=("fog", "mean")) * 100; print("OUT season/hour (lower, upper, model)", c, {k_: tuple(v) for k_, v in zip(q.index, q.round(1).to_numpy().tolist())}); r = g[g.y.isna()]; print("OUT unknown", c, "with rain %.2f, all with rain %.2f, RealFog there %.2f" % ((r.rain >= .1).mean(), (g.rain >= .1).mean(), r.fog.mean()))
        if cut == .35: Path("co2").mkdir(exist_ok=True); M.assign(d=[dist[c][q] for c, q in zip(M.cam, M.pid)]).to_pickle("co2/matched2.pkl")
    M["y"], _ = haze(M, .35, dist); vis("47821099999", range(2005, 2015), "Asosan 1,142 m")
    for c, h0, h1 in ((58, 1100, 1200), (101, 1100, 1200), (60, 1100, 1300)):
        g = M[(M.cam == c) & M.h.between(h0, h1) & M.t0.dt.hour.isin([9, 12, 15])]; f = lambda v: 100 * v.groupby([g.t0.dt.month, g.t0.dt.hour]).mean().mean(); print("OUT 9-15 h", c, h0, h1, "m: lower %.1f upper %.1f RealFog %.1f distance %.1f km" % (f(g.y.fillna(0)), f(g.hid), f(g.fog), np.mean([dist[c][q] for q in g.pid.unique()])))  # noqa: E731


def vis(s, years, nm):
    """How much wider 'visibility below the distance of the slope' is than fog (below 1 km), at a mountain station by day."""
    from realfog import isd
    S = pd.concat([x for x in (isd((y, s)) for y in years) if x is not None]).dropna(subset=["vis"]).drop_duplicates("t"); S["j"] = S.t + pd.Timedelta("9h"); S = S[S.j.dt.hour.isin([9, 12, 15])]; f = lambda v: round(100 * S.groupby([S.j.dt.month, S.j.dt.hour]).vis.apply(lambda x: (x < v).mean()).mean(), 1); V = (500, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 8000); print("OUT visibility", nm, "n", len(S), {v: f(v) for v in V})  # noqa: E731


def visall():
    """The same at other mountain stations of Japan."""
    for s, nm, y in (("47821099999", "Asosan 1142 m", range(2005, 2015)), ("47818099999", "Unzendake 678 m", range(2013, 2023)), ("47690099999", "Nikko 1292 m", range(2013, 2023)), ("47622099999", "Karuizawa 999 m", range(2013, 2023)), ("47894099999", "Tsurugisan 1945 m", range(1991, 2001)), ("47751099999", "Ibukiyama 1376 m", range(1991, 2001))):
        try: vis(s, y, nm)
        except ValueError: print("OUT no record", nm)


def ratio(s, years):
    """r(distance) by season at a station: share of visibility below 1 km over share below the distance (day hours)."""
    from realfog import isd
    S = pd.concat([x for x in (isd((y, s)) for y in years) if x is not None]).dropna(subset=["vis"]).drop_duplicates("t"); S["j"] = S.t + pd.Timedelta("9h"); S = S[S.j.dt.hour.isin([6, 9, 12, 15, 18])]; S["w"] = S.j.dt.month.between(5, 10); X = np.arange(1000, 13001, 250); R = {}
    for w, g in S.groupby("w"): v = np.array([(g.vis < x).mean() for x in X]); R[bool(w)] = v[0] / np.maximum(v, 1e-6)
    return lambda d, w: np.where(w, np.interp(d * 1000, X, R[True]), np.interp(d * 1000, X, R[False]))


def distance(src="co2"):
    """C1 and C2 again with the photographs turned from 'visibility below the distance of the slope' into fog (below 1 km)."""
    from sklearn.metrics import roc_auc_score as auc
    M = pd.read_pickle(G1(f"{src}/**/matched2.pkl")); w = M.t0.dt.month.between(5, 10).to_numpy(); R = {"Asosan": ratio("47821099999", range(2005, 2015)), "Unzendake": ratio("47818099999", range(2013, 2023)), "Nikko": ratio("47690099999", range(2013, 2023))}
    for nm, f in R.items(): print("OUT r", nm, {d: (round(float(f(d, True)), 2), round(float(f(d, False)), 2)) for d in (1, 1.5, 2, 2.5, 3, 4)})
    for nm, f in R.items():
        M["fogseen"] = M.hid * f(M.d.to_numpy(), w); e = []
        for c, g in M.groupby("cam"):
            s = shape(g.assign(hid=g.fogseen)); e += [s["fog_top"] - s["hid_top"], s["fog_mid"] - s["hid_mid"]]; print("OUT distance", nm, c, "slope %.2f model %.2f ratio %.2f | top %.1f model %.1f | middle %.1f model %.1f" % (s["hid_slope"], s["fog_slope"], s["fog_slope"] / s["hid_slope"], s["hid_top"], s["fog_top"], s["hid_mid"], s["fog_mid"]))
            if nm == "Asosan": q = g.groupby("h")[["fogseen", "fog"]].mean() * 100; print("OUT profile2", c, {int(h): tuple(v) for h, v in zip(q.index, q.round(1).to_numpy().tolist())}); q = 100 * g.groupby([g.t0.dt.month.between(5, 10).map({True: "May-Oct", False: "Nov-Apr"}), g.t0.dt.hour])[["fogseen", "fog"]].mean(); print("OUT hours2", c, {k: tuple(v) for k, v in zip(q.index, q.round(1).to_numpy().tolist())}); L0 = np.log(g.fog / (1 - g.fog)); no = 1 / (1 + np.exp(-(L0 - .755 * np.clip((g.zm - 400) / 600, 0, 1)))); s0 = shape(g.assign(hid=g.fogseen, fog=no)); print("OUT without the level correction of Japan", c, "top %.1f model %.1f | middle %.1f model %.1f" % (s0["hid_top"], s0["fog_top"], s0["hid_mid"], s0["fog_mid"]))
        print("OUT distance", nm, "mean abs difference %.1f signed %.1f" % (np.mean(np.abs(e)), np.mean(e)))


def clearest(no, n=6):
    """The clearest photographs of a camera (most fine detail in the upper two thirds, different months), for fitting the direction of the view."""
    import shutil
    from PIL import Image
    no = int(no); F = sorted(glob.glob(f"im/**/{no}/*.jpg", recursive=True) or glob.glob("im/**/*.jpg", recursive=True)); R = []
    for f in F:
        t = pd.to_datetime(Path(f).stem, format="%Y%m%d%H%M")
        if not 5 <= t.month <= 10: continue
        im = Image.open(f); a = np.asarray(im.convert("L")).astype(np.float32); c = np.asarray(im.resize((96, 54))).astype(float); sky = c[:12]; R.append((f, t, a.shape[0], float(np.abs(hp(a[: a.shape[0] * 2 // 3])).mean()), float((sky[..., 2] - sky[..., 0]).mean())))
    D = pd.DataFrame(R, columns=["f", "t", "H", "e", "blue"]); print("OUT", no, "shapes by month", D.groupby([D.t.dt.strftime("%Y-%m"), "H"]).size().to_dict()); D = D[D.H == D.H.mode()[0]]; D["r"] = D.e.rank(pct=True) + D.blue.rank(pct=True); D["m"] = D.t.dt.strftime("%Y-%m"); Q = D.sort_values("r", ascending=False).drop_duplicates("m").head(int(n)); Path("rd/clear").mkdir(parents=True, exist_ok=True)
    for f in Q.f: shutil.copy(f, f"rd/clear/{no}_{Path(f).stem}.jpg")
    print("OUT clear", no, [Path(f).stem for f in Q.f])

if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
