"""Figures of the data article: the fog map in two half-years, and the base map against observed frequencies (values of stage 35)."""
import glob, io, urllib.request, zipfile
from pathlib import Path
import numpy as np, rasterio as rio, geopandas as gpd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": .5}); INK, MUT, LAND = "#191919", "#666666", "#e6e6e1"; O = Path("fig"); O.mkdir(exist_ok=True)
C = LinearSegmentedColormap.from_list("b", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
u = urllib.request.Request("https://naciscdn.org/naturalearth/10m/physical/ne_10m_land.zip", headers={"User-Agent": "Mozilla/5.0"}); Path("ne").mkdir(exist_ok=True); zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(u, timeout=120).read())).extractall("ne"); L = gpd.read_file("ne/ne_10m_land.shp").clip((122, 23, 150, 47))
f = glob.glob("v13/**/*_fog.tif", recursive=True)[0]
with rio.open(f) as r: A = r.read([1, 2]).astype(float); b = r.bounds; print("OUT", r.count, r.width, r.height, r.dtypes[0], r.nodata, tuple(round(v, 3) for v in b), r.res, r.scales, r.descriptions)
A[A == 65535] = np.nan; A /= 100; ii, jj = np.nonzero(~np.isnan(A[0])); print("OUT cells", len(ii), "lon %.3f to %.3f, lat %.3f to %.3f" % (b.left + jj.min() * .005, b.left + (jj.max() + 1) * .005, b.top - (ii.max() + 1) * .005, b.top - ii.min() * .005), "| quantiles", np.nanquantile(A[0], [.05, .5, .95]).round(1), np.nanquantile(A[1], [.05, .5, .95]).round(1))
M = {"Yakushima": (130.50, 30.34), "Kirishima": (130.86, 31.93), "Aso": (131.10, 32.88), "Kuju": (131.25, 33.09), "Unzen": (130.29, 32.76), "Daisen": (133.54, 35.37), "Hiruzen": (133.67, 35.33), "Ibuki": (136.41, 35.42), "Hotaka": (137.65, 36.29), "Tateyama": (137.62, 36.57), "Hiuchi": (138.07, 36.92), "Hiuchigatake": (139.29, 36.95), "Akagi": (139.19, 36.56)}  # public coordinates of the summits
fig, ax = plt.subplots(2, 2, figsize=(7.1, 7.9), gridspec_kw=dict(height_ratios=[1.12, 1], hspace=.13, wspace=.09, left=.055, right=.985, top=.965, bottom=.115))
for k, t in enumerate(("May–October", "November–April")):
    for q, (w, e, s, n) in enumerate(((128.4, 146.2, 30.0, 45.8), (129.3, 132.3, 30.1, 34.1))):
        a = ax[q, k]; L.plot(ax=a, color=LAND, linewidth=0, zorder=1); im = a.imshow(A[k], extent=(b.left, b.right, b.bottom, b.top), cmap=C, vmin=0, vmax=50, interpolation="nearest", interpolation_stage="data", zorder=2); a.set_xlim(w, e); a.set_ylim(s, n); a.set_aspect(1 / np.cos(np.radians((s + n) / 2))); a.set_xlabel(""); a.set_ylabel(""); a.tick_params(labelsize=7, color=MUT, labelcolor=MUT, width=.5, length=2.5); a.xaxis.set_major_formatter(lambda v, _: f"{v:g}°E"); a.yaxis.set_major_formatter(lambda v, _: f"{v:g}°N"); a.set_title("(%s) %s, %s" % ("abcd"[2 * q + k], ("Japan", "Kyushu")[q], t), loc="left", fontsize=8.5, color=INK)
        if q: a.set_xticks([130, 131, 132]); a.set_yticks([31, 32, 33, 34])
        else: a.set_xticks([130, 135, 140, 145])
        if k == 0: p = [(x, y) for x, y in M.values() if w < x < e and s < y < n]; a.scatter(*zip(*p), s=(20, 70)[q], facecolors="none", edgecolors="#f47230", linewidths=1, zorder=4)
        if k == 0 and q: [a.annotate(m, M[m], xytext=d, textcoords="offset points", fontsize=7.5, color=INK, ha=h, va="center", zorder=5) for m, d, h in (("Yakushima", (9, 0), "left"), ("Kirishima", (9, 0), "left"), ("Aso", (9, -4), "left"), ("Kuju", (9, 5), "left"), ("Unzen", (-8, -9), "right"))]
c = fig.add_axes([.3, .055, .42, .013]); B = fig.colorbar(im, cax=c, orientation="horizontal", extend="max"); B.set_label("Share of hours with visibility below 1 km (%)", fontsize=8); B.ax.tick_params(labelsize=7, width=.5, length=2); B.outline.set_linewidth(0)
for e in ("png", "pdf"): fig.savefig(O / f"figure1.{e}", dpi=300)
P = dict(Karuizawa=(4.9, 4.1, 1), Nikko=(8.6, 8.3, 1), Ibuki=(39.0, 28.1, 1), Unzen=(5.8, 8.8, 1), Aso=(17.8, 19.3, 1), Tsurugi=(34.8, 30.6, 1), Kawaguchiko=(1.4, 3.2, 0), Matsumoto=(.7, .3, 0), Suwa=(.4, .5, 0), Oyama=(30., 33.3, 0), Rokko=(16.2, 12.8, 0), Yashima=(21.2, 11.8, 0), Sugadaira=(2.3, 2.8, 0), Akagi=(15.0, 29.3, 0))
S = dict(Yakushima=(34.1, 48.5), Aso=(12.8, 11.1), Kirishima=(34.2, 33.9), Kuju=(16.6, 22.5), Karasugasen=(29.9, 20.1), Daisenji=(32.9, 27.9), Hiruzen=(14.7, 15.0), Hotaka=(21.5, 26.4), Hiuchi=(30.4, 40.7), Hiuchigatake=(16.5, 24.8), Tateyama=(33.5, 33.5))
fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.75), sharey=True, gridspec_kw=dict(left=.075, right=.985, top=.92, bottom=.125, wspace=.06)); off = {"Oyama": (-6, 4), "Karuizawa": (7, 0), "Kawaguchiko": (-2, 10), "Sugadaira": (7, -4), "Matsumoto": (8, -2), "Suwa": None, "Unzen": (-5, 6), "Nikko": (7, 0), "Rokko": (-7, 1), "Yashima": (7, 0), "Tateyama": (5, -7), "Kirishima": (6, 3), "Daisenji": (6, -2), "Hotaka": (6, 4)}
for a, t, D in ((ax[0], "(a) Measured fog, 14 places", P), (ax[1], "(b) Photographed slopes, May–October, 09–15 h", S)):
    a.plot([0, 52], [0, 52], color="#b5b5b0", lw=.8, zorder=1); a.set_xlim(-1.5, 52); a.set_ylim(-1.5, 52); a.set_title(t, loc="left", fontsize=8.5, color=INK); a.set_xlabel("Observed share of hours (%)"); a.grid(color="#efefec", lw=.6); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in ("top", "right")]; a.tick_params(labelsize=7.5, color=MUT, labelcolor=MUT, width=.5, length=2.5)
    for n, v in D.items():
        used = len(v) == 3 and v[2]; a.scatter(v[0], v[1], s=34, facecolors="#ffffff" if used else "#257de0", edgecolors="#257de0", linewidths=1.3, zorder=3); d = off.get(n, (6, 0))
        if d: a.annotate("Matsumoto, Suwa" if n == "Matsumoto" else n, v[:2], xytext=d, textcoords="offset points", fontsize=7, color=INK, va="center", ha="right" if d[0] < -4 else "left")
ax[0].set_ylabel("RealFog Japan before local adjustment (%)"); ax[0].legend(handles=[ax[0].scatter([], [], s=34, color="#257de0"), ax[0].scatter([], [], s=34, facecolors="#ffffff", edgecolors="#257de0", linewidths=1.3)], labels=["not used in the model", "used to set the level for Japan"], loc="upper left", fontsize=7.5, frameon=False)
for e in ("png", "pdf"): fig.savefig(O / f"figure2.{e}", dpi=300)
v = np.array([x[:2] for x in P.values() if not x[2]]); w = np.array([x[:2] for x in S.values()]); print("OUT check: eight places %.2f, eleven slopes %.2f" % (abs(v[:, 0] - v[:, 1]).mean(), abs(w[:, 0] - w[:, 1]).mean()))
