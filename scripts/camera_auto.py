"""Automatic reading of the mountain cameras of Kyushu: is the ridge (or the camera itself) in cloud? (docs/CAMERA_AUTO.md)
Pictures: the monthly releases cams-YYYYMM, unpacked anywhere (…/img/<camera>/<day>/<time>.jpg). Source: 気象庁ホームページ「監視カメラ画像」を加工して作成.
  test IMG            leave-one-day-out test against data/camera_labels_202612.csv
  read IMG OUT.csv    probability for every daytime picture (hours 8 to 15), trained on all labels"""
import sys, re, glob
from pathlib import Path
import numpy as np, pandas as pd
# part of the picture that holds the ridge: left, top, right, bottom
BOX = {50201: (0, .45, .86, .92), 50202: (0, .12, 1, .88), 50203: (0, .6, 1, .95), 50301: (0, .55, 1, 1), 50302: (0, .6, 1, .95), 50401: (0, .3, .95, .95), 50402: (.08, .2, 1, .88), 50501: (0, .58, 1, .95), 50502: (0, .45, 1, 1), 50504: (.05, .3, 1, .8), 50505: (.3, .07, 1, .7), 50506: (0, .15, 1, .75), 50507: (0, .18, 1, 1), 50508: (0, .78, .5, .95), 50601: (.2, .66, 1, .96), 50602: (0, .6, 1, .94), 50801: (.2, .5, .95, .97), 50901: (0, .38, 1, .75), 51001: (.1, .48, 1, .95), 51002: (0, .2, 1, .8), 51102: (.1, .46, 1, .8), 51301: (0, .42, 1, .97)}
SITE = {50504, 50506, 51002}                                # read as "camera in cloud" (c); the others as "ridge in cloud" (s)
F = ["ncc", "cov", "con", "sky", "top", "med"]; X = F + ["r_" + k for k in F]


def index(img):
    c = pd.read_csv("data/kyushu_cameras.csv").set_index("cam"); R = {}
    for f in glob.glob(f"{img}/**/*.jpg", recursive=True):
        m = re.search(r"([0-9]+_[0-9A-Za-z]+)/\d{8}/(\d{14})\.jpg$", f)
        if m and m[1] in c.index: R[(int(c.vc[m[1]]), m[2])] = f
    d = pd.DataFrame([(v, pd.to_datetime(t, format="%Y%m%d%H%M%S"), f) for (v, t), f in R.items()], columns=["camera", "t", "f"]); return d[d.camera.isin(BOX) & d.t.dt.hour.between(8, 15)].sort_values(["camera", "t"]).reset_index(drop=True)


def grad(vc, f):
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    im = Image.open(f).convert("L"); w, h = im.size; l, t, r, b = BOX[vc]; im = im.crop((int(l * w), int(t * h), int(r * w), int(b * h))); return np.gradient(gaussian_filter(np.asarray(im.resize((240, int(round(240 * im.size[1] / im.size[0]))), Image.LANCZOS), float), 1.))


def reference(G):
    """Mean edges of clear pictures, and the skyline with its highest part."""
    n = [np.percentile(np.hypot(*g), 98) + 1e-6 for g in G]; ry, rx = (np.mean([g[k] / m for g, m in zip(G, n)], 0) for k in (0, 1)); e = np.hypot(ry, rx); H, W = e.shape; thr = .8 * np.percentile(e, 90); r = np.array([np.flatnonzero(e[:, j] > thr)[0] if (e[:, j] > thr).any() else np.argmax(e[:, j]) for j in range(W)]); r = np.array([r[j] + np.argmax(e[r[j]:min(r[j] + 4, H), j]) for j in range(W)]); k = (r > 1) & (r < H - 2); return ry, rx, e > np.percentile(e, 88), r[k], np.arange(W)[k], r[k] <= np.percentile(r[k], 30)


def feats(g, ref):
    """How much of the reference edges is seen: whole picture, skyline, highest part of the skyline."""
    ry, rx, m, r, c, top = ref; e, n = np.hypot(*g), np.hypot(ry, rx) + 1e-6; al = (g[0] * ry + g[1] * rx) / n; s = np.maximum.reduce([np.roll(al, k, 0) for k in (-1, 0, 1)]); v = s[r, c]
    return np.array([(al * n)[m].sum() / np.sqrt((n[m] ** 2).sum() * ((e[m] ** 2).sum() + 1e-6)), np.mean(s[m] > 1), np.log(np.percentile(e, 95) + .1), np.mean(v > 1.2), np.mean(v[top] > 1.2), np.log(np.median(np.maximum(v[top], .05)))])


def table(d, y, skip_same_day=True):
    """Features of every picture against clear labelled pictures of the same camera (other days only)."""
    o = np.full((len(d), 12), np.nan)
    for vc, g in d.groupby("camera"):
        G = {i: grad(vc, f) for i, f in g.f.items()}; day = g.t.dt.date
        for u in day.unique():
            tr = [i for i in g.index if y[i] == 0 and not (skip_same_day and day[i] == u)]
            if len(tr) < 3: continue
            ref = reference([G[i] for i in tr]); C = np.array([feats(G[i], ref) for i in tr]); mu, sd = np.median(C, 0), np.maximum(np.subtract(*np.percentile(C, [75, 25], axis=0)), [.03, .03, .1, .05, .05, .15])
            for i in day.index[day == u]: f = feats(G[i], ref); o[i] = np.r_[f, ((f - mu) / sd).clip(-12, 6)]
    return pd.DataFrame(o, columns=X, index=d.index)


def model():
    from sklearn.ensemble import ExtraTreesClassifier
    return ExtraTreesClassifier(400, min_samples_leaf=3, random_state=0, n_jobs=-1)


def labels(d):
    t = pd.read_csv("data/camera_labels_202612.csv", parse_dates=["time_jst"]); v = np.where(t.camera.isin(SITE), t.c, t.s); m = dict(zip(zip(t.camera, t.time_jst.astype(str)), np.where(v == 9, -1, (v > 0) * 1))); return np.array([m.get((c, str(x.floor("min"))), -1) for c, x in zip(d.camera, d.t)])


def test(img):
    d = index(img); y = labels(d); A = table(d, y); k = (y >= 0) & A.notna().all(axis=1).to_numpy(); p = np.full(len(d), np.nan)
    for u in d.t.dt.date.unique(): w = (d.t.dt.date == u).to_numpy(); tr = k & ~w; te = k & w; p[te] = model().fit(A[tr], y[tr]).predict_proba(A[te])[:, 1] if te.any() else 0
    q, z = p[k], y[k]; a = ((q > .5) == z).mean(); e = z.mean() * (q > .5).mean() + (1 - z.mean()) * (q <= .5).mean(); s = abs(q - .5) >= .2; print("pictures %d, accuracy %.3f, kappa %.3f; probability below .3 or above .7: %.0f%% of the pictures, accuracy %.3f" % (k.sum(), a, (a - e) / (1 - e), 100 * s.mean(), ((q > .5) == z)[s].mean()))


def read(img, out):
    d = index(img); y = labels(d); A = table(d, y); L = (y >= 0) & A.notna().all(axis=1).to_numpy(); k = A.notna().all(axis=1).to_numpy(); d["in_cloud"] = np.nan; d.loc[k, "in_cloud"] = model().fit(A[L], y[L]).predict_proba(A[k])[:, 1].round(3); d["read_as"] = np.where(d.camera.isin(SITE), "camera", "ridge"); d["check"] = (abs(d.in_cloud - .5) < .2) * 1; d["time_jst"] = d.t.dt.strftime("%Y-%m-%d %H:%M"); d[["camera", "time_jst", "read_as", "in_cloud", "check"]].to_csv(out, index=False); print(len(d), "pictures,", int(k.sum()), "read,", int(d.check.sum()), "to be checked by eye")


if __name__ == "__main__": dict(test=lambda: test(sys.argv[2]), read=lambda: read(*sys.argv[2:4]))[sys.argv[1]]()
