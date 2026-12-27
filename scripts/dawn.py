"""Early-morning and evening low cloud (docs/DAWN_PLAN.md). classify | count YEAR | score"""
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gk2a as g, gk2a_hourly as gh, slope_japan as sj, slope_v12_full as v12, slope_v13 as v13, slope_v131 as v131, hima500 as hm
HU = (21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7, 8); HJ = tuple(range(6, 18)); MO = (5, 6, 7, 8); HS = list(range(6, 19))


def sunward(t, la, lo, h=1000.):
    """Grid row and column below the point where the line from the ground to the sun reaches h metres; also the sun height (deg)."""
    import slope_geocheck2 as g2
    v = np.array([np.asarray(g2.sun(t.to_pydatetime(), a, o), float) for a, o in zip(la, lo)]); u = np.maximum(v[:, 2], .1); A, O = la + h * v[:, 1] / u / 111200, lo + h * v[:, 0] / u / (111200 * np.cos(np.radians(la))); return np.round((sj.N - A) / sj.D - .5).astype(int), np.round((O - sj.W) / sj.D - .5).astype(int), np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))


def count(year):
    q = np.load("p/px.npz"); G = v12.geo(); Mv = v13.Mover(G, q); L = g.Look(q); P = len(q["z"]); O = v12.offsets(); of = g.offs(); r0, _, c0, _ = v13.window(G); lim = np.maximum(4000, G["z"] + 2000); near = lambda u: min((23, 1, 3, 6), key=lambda x: abs((x + 9) % 24 - (u + 9) % 24)); K, Q, Hd = (np.zeros((len(MO), 12, 2, P), np.uint8) for _ in range(3)); Kn = np.zeros((len(MO), 12, P), np.uint8); U = pd.read_csv(glob.glob("sun/**/stations.csv", recursive=True)[0]); la, lo = U.lat.to_numpy(), U.lon.to_numpy(); SN = np.load(glob.glob("sn/**/snow.npz", recursive=True)[0])["S"]; fu = L.full; at = lambda i, j: fu[np.clip(i, 0, sj.NR - 1), np.clip(j, 0, sj.NC - 1)]; s0 = at(np.round((sj.N - la) / sj.D - .5).astype(int), np.round((lo - sj.W) / sj.D - .5).astype(int)); print("OUT stations", len(U), "on land pixels", int((s0 >= 0).sum())); R = []  # noqa: E731
    for f in sorted(glob.glob(f"g/**/m_{year}-*.npz", recursive=True)):
        m = Path(f).stem[2:]
        if int(m[-2:]) not in MO: continue
        M = np.load(f); T = [pd.Timestamp(str(x)) for x in M["t"]]; HH = np.load(str(Path(f).parent / f"hh_{m}.npz"))["h"]; src = "gyd" if "gd-" in f or "/d/" in f else "gyh"; Y = np.concatenate([np.load(glob.glob(f"{src}/**/y{k}_{m}.npz", recursive=True)[0])["y"] for k in range(sj.NCH)], 1); assert len(Y) == len(T), (f, len(Y), len(T)); off = {h: of(m, h) for h in g.HRS}
        for i, t in enumerate(T):
            j = t + pd.Timedelta(hours=9); u = int(M["u"][i]); h = HU.index(u)
            if j.month not in MO: continue
            a, b = O.get((f"{t:%Y-%m}", int(M["s"][i]), near(u)), O.get((f"{t:%Y-%m}", 9, near(u)), (0., 0.))); Rr, Cc = G["R"] + a - r0, G["C"] + b - c0; hid = v131.flag(HH[i], Rr, Cc, lim); n = HH[i][np.round(Rr).astype(int), np.round(Cc).astype(int)].astype(np.float32) * 50; _, H = Mv.index(Mv.field(HH[i]), (a, b), 0); x = L.index(H, off[23 if u in (21, 22, 23) else 1]); y = np.where(SN[MO.index(j.month)], 255, gh.seen(Y[i], x, hid)).astype(np.uint8)
            c = MO.index(j.month), h, int((j.tz_convert(None).normalize() - pd.Timestamp("2020-08-01")).days // 10 % 2); v = y < 255; K[c] += y == 1; Q[c] += v; Hd[c] += y == 2; Kn[c[0], h] += v & (y < 2) & (n > 0) & (n <= lim); I, J, el = sunward(t, la, lo); s1 = at(I, J); R.append(np.stack([np.full(len(U), j.year * 1000000 + j.month * 10000 + j.day * 100 + HJ[h]), np.arange(len(U)), np.where(s0 >= 0, y[s0], 255), np.where(s1 >= 0, y[s1], 255), np.round(el)], 1).astype(np.int64))
        print("OUT", m, src, len(T), flush=True)
    Path("ct").mkdir(exist_ok=True); np.savez_compressed(f"ct/dw_{year}.npz", K=K, Q=Q, H=Hd, N=Kn, st=np.concatenate(R)); k, n = K.sum((0, 2)).astype(float).sum(1), Q.sum((0, 2)).astype(float).sum(1); print("OUT", year, "low by hour", dict(zip(HJ, np.round(k / np.maximum(n, 1), 3))))


def sunshine(fs, rng):
    """Sunshine share (of the clear-sky value) when GK2A says clear, low or hidden, by station and hour."""
    S = np.concatenate([np.load(f)["st"] for f in fs]); X = {Path(f).stem[4:]: np.load(f)["x"] for f in glob.glob("sun/**/sun_*.npz", recursive=True)}; D = pd.DataFrame(S, columns=["t", "s", "over", "sun", "el"]); D["h"], D["d"], D["m"], D["y"] = D.t % 100, D.t // 100 % 100, D.t // 10000 % 100, D.t // 1000000; v = np.full(len(D), np.nan)
    for (y, m), ix in D.groupby(["y", "m"]).indices.items():
        x = X.get(f"{y}-{m:02d}")
        if x is not None: r = D.iloc[ix]; k = r.h.to_numpy() - 6; v[ix] = (x[r.s, r.d - 1, k] + x[r.s, r.d - 1, k + 1]) / 2
    D["v"] = v; D = D[np.isfinite(D.v)]; top = D.groupby(["s", "m", "h"]).v.transform(lambda x: x.quantile(.95)); D = D[(top >= .5)]; D["r"] = np.clip(D.v / top[D.index], 0, 1); out = {}
    for c in ("sun", "over"):
        g_ = D[D[c] <= 2].groupby(["s", "h", c]).r.agg(["mean", "size"]).reset_index(); g_ = g_[g_["size"] >= 15]; w = g_.pivot_table(index=["s", "h"], columns=c, values="mean"); w["d"] = w[0] - w[1]; out[c] = w
    k = D[D["sun"] <= 1]; hit = k.assign(ok=np.where(k["sun"] == 1, k.r < .5, k.r >= .5)).groupby(["h", "sun"]).ok.mean().unstack(); return out, hit, D


def score():
    import two_sat as ts
    rng = np.random.default_rng(0); bt = ts.boot(rng); q = np.load("p/px.npz"); G = v12.geo(); z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; hill = z >= 200; hl = q["z"] >= 200; fs = sorted(glob.glob("ct/**/dw_*.npz", recursive=True)); tot = lambda k: sum(np.load(f)[k].astype(np.float32) for f in fs); K, Q, H, N = tot("K"), tot("Q"), tot("H"), tot("N"); full = lambda x: (lambda o: (o.__setitem__((q["i"], q["j"]), x), o)[1])(np.full((sj.NR, sj.NC), np.nan, np.float32))  # noqa: E731
    def fr(k, n, need): ok = (n >= need).all(0); return np.where(ok, (k / np.maximum(n, 1)).mean(0), np.nan)
    ms = lambda h: slice(0, 3) if HJ[h] == 6 else slice(0, 4)  # noqa: E731
    F = np.stack([fr(K[ms(h), h].sum(1), Q[ms(h), h].sum(1), 15) for h in range(12)]); V = np.stack([fr(K[ms(h), h].sum(1), (Q - H)[ms(h), h].sum(1), 8) for h in range(12)]); NO = np.stack([fr(N[ms(h), h], Q[ms(h), h].sum(1), 15) for h in range(12)]); half = [np.stack([fr(K[ms(h), h, s], Q[ms(h), h, s], 7) for h in range(12)]) for s in (0, 1)]; mid = [5, 6, 7]; mj = lambda A, B: np.stack([fr(A[:3, h].sum(1), B[:3, h].sum(1), 15) for h in mid]).mean(0); hm6 = [np.stack([fr(K[:3, h, s], Q[:3, h, s], 7) for h in mid]).mean(0) for s in (0, 1)]; del mj  # noqa: E731
    E = {"7時": (half[0][1] - half[0][mid].mean(0), half[1][1] - half[1][mid].mean(0)), "6時": (half[0][0] - hm6[0], half[1][0] - hm6[1]), "夕方": (half[0][[10, 11]].mean(0) - half[0][mid].mean(0), half[1][[10, 11]].mean(0) - half[1][mid].mean(0))}; Fm, Nm = [full(x) for x in F], [full(x) for x in NO]; Em = {k: tuple(full(x) for x in v) for k, v in E.items()}; R = []
    for a in range(0, sj.NR, 200):
        for o in range(0, sj.NC, 200):
            s = np.s_[a:a + 200, o:o + 200]; d = dict(lat=int(sj.N - 1 - a / 200), lon=int(sj.W + o / 200)); base = hill[s] & np.isfinite(Fm[3][s])
            if base.sum() < 400: continue
            for h in range(12):
                m = base & np.isfinite(Fm[h][s]) & np.isfinite(Nm[h][s])
                if m.sum() >= 400: x, y = hm.resid(Fm[h][s], z[s], m)[0], hm.resid(Nm[h][s], z[s], m)[0]; k = np.isfinite(x) & np.isfinite(y); d[f"n{HJ[h]}"] = ts.cc(x[k], y[k]); d[f"f{HJ[h]}"] = float(Fm[h][s][m].mean())
            for n, (x, y) in Em.items():
                m = base & np.isfinite(x[s]) & np.isfinite(y[s])
                if m.sum() >= 400: u, w = hm.resid(x[s], z[s], m)[0], hm.resid(y[s], z[s], m)[0]; k = np.isfinite(u) & np.isfinite(w); d["rep_" + n] = ts.cc(u[k], w[k])
            R.append(d)
    C = pd.DataFrame(R); gr = (C.lat // 2 * 1000 + C.lon // 2).to_numpy(); so, hit, D = sunshine(fs, rng); W = so["sun"]; piv = W.d.unstack("h"); po = so["over"].d.unstack("h"); ref = piv[[9, 10, 11]].mean(axis=1); fm = lambda x: f"{x[0]:+.3f}（{x[1]:+.3f}〜{x[2]:+.3f}）、{x[3]}/{x[4]}"; J, T = {}, {}  # noqa: E731
    for n, hs in (("7時", [7]), ("6時", [6]), ("夕方", [16, 17])):
        e = piv[hs].mean(axis=1) if all(h in piv for h in hs) else ref * np.nan; k = (e.notna() & ref.notna()).to_numpy(); ra = e[k].mean() / ref[k].mean() if k.sum() >= 5 else np.nan; b = [(lambda i: e[k].to_numpy()[i].mean() / ref[k].to_numpy()[i].mean())(rng.integers(0, k.sum(), k.sum())) for _ in range(5000)] if k.sum() >= 5 else [np.nan]; nn = C[[f"n{h}" for h in hs if f"n{h}" in C]].mean(axis=1); r9 = C[["n9", "n10"]].mean(axis=1); kk = nn.notna() & r9.notna(); rn = nn[kk].mean() / r9[kk].mean() if kk.any() else np.nan; pn = (nn[kk] > 0).mean() if kk.any() else np.nan; rp = C.get("rep_" + n, pd.Series(np.nan, C.index)); a, c, e_ = ra >= .8, rn >= .8 and pn >= .8, rp.median() >= .5 and (rp.dropna() > 0).mean() >= .8; T[n] = f"|{n}|{int(k.sum())}|{ra:.2f}（{np.quantile(b, .025):.2f}〜{np.quantile(b, .975):.2f}）|{rn:.2f}、正 {100 * pn:.0f}%（{int(kk.sum())}区画）|{rp.median():.2f}、正 {100 * (rp.dropna() > 0).mean():.0f}%（{int(rp.notna().sum())}区画）|{'満たす' if a and c and e_ else '満たさない'}|"; J[n] = [bool(a), bool(c), bool(e_)]
    hd = "|時刻|" + "|".join(f"{h}時" for h in HJ) + "|"; row = lambda n, x: f"|{n}|" + "|".join(x) + "|"; w_ = lambda c, k: [f"{100 * W[k].unstack('h')[h].mean():.0f}%" if h in W[k].unstack("h") else "" for h in HJ]  # noqa: E731
    md = ["# 早朝と夕方の低い雲：結果（5〜8月、2023年8月〜2026年8月。6時は5〜7月）", "", "手順：docs/DAWN_PLAN.md", "", hd, "|---|" + "---:|" * 12, row("観測回数（山地の中央値）", [f"{np.median(Q[ms(h), h].sum((0, 1))[hl]):.0f}" for h in range(12)]), row("値のある山地の割合", [f"{100 * np.isfinite(F[h][hl]).mean():.0f}%" for h in range(12)]), row("低い雲の頻度（山地の平均）", [f"{100 * np.nanmean(F[h][hl]):.1f}%" for h in range(12)]), row("隠れた時刻を除いた頻度", [f"{100 * np.nanmean(V[h][hl]):.1f}%" for h in range(12)]), row("縞（南北）", [f"{v13.grid_ratio(F[h], G, q, hl & np.isfinite(F[h]))[0]:.2f}" if np.isfinite(F[h][hl]).mean() > .3 else "" for h in range(12)])]
    md += ["", f"## 検証1：地上の日照計（{piv.shape[0]}地点。晴天の値に対する日照の割合、太陽の方向の画素）", "", hd, "|---|" + "---:|" * 12, row("衛星が「晴れ」の時", w_("sun", 0)), row("衛星が「低い雲」の時", w_("sun", 1)), row("衛星が「隠れた」の時", w_("sun", 2)), row("差（晴れ−低い雲）", [f"{100 * piv[h].mean():.0f}" if h in piv else "" for h in HJ]), row("　同、真上の画素", [f"{100 * po[h].mean():.0f}" if h in po else "" for h in HJ]), row("「晴れ」で日照が半分以上", [f"{100 * hit[0][h]:.0f}%" if h in hit.index else "" for h in HJ]), row("「低い雲」で日照が半分未満", [f"{100 * hit[1][h]:.0f}%" if h in hit.index else "" for h in HJ])]
    md += ["", "## 検証2：NOAAのひまわりの雲（同じ標高での差の相関、区画の平均）", "", hd, "|---|" + "---:|" * 12, row("相関", [f"{C[f'n{h}'].mean():.2f}" if f"n{h}" in C else "" for h in HJ]), "", "## 判定", "", "|層|地点|1 日照の差の比（9〜11時に対して）|2 NOAAとの相関の比、正の区画|3 再現性（昼との差）|判定|", "|---|---:|---|---|---|---|", *T.values(), "", "→ " + "、".join(f"{n}：**{'追加の層の候補' if all(v) and (n != '6時' or all(J['7時'])) else '層にしない'}**" for n, v in J.items())]
    Path("res").mkdir(exist_ok=True); C.round(4).to_csv("res/cells.csv", index=False); json.dump(J, open("res/verdict.json", "w")); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md)); Path("lay").mkdir(exist_ok=True); np.savez_compressed("lay/dawn.npz", F=F.astype(np.float32), V=V.astype(np.float32), n=Q.sum((0, 2)).astype(np.uint16))


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; {"count": lambda: count(a[0]), "score": score}[c]()
