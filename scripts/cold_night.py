"""Cold half-year, night (about 01:40 JST): the four checks of V1.9 with the same rule, and the test for snow in the daytime map (docs/COLDSEASON_PLAN.md). Run with SEASON=cold. score. Aggregates only."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, night_map as nm, night_score as ns, cold_day as cd
assert nm.WINTER; KYB = ns.KYB; BANDS = ((0, 200), (200, 600), (600, 1000), (1000, 1400), (1400, 3800))


def fields(q, full):
    f = np.load(glob.glob("cdf/**/fields.npz", recursive=True)[0]); return {k: full(f[k]) for k in f.files}


def score():
    import kyushu_month as km
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); L = ns.load(); full = lambda v: km.full(np.asarray(v, np.float32), q); z = np.nan_to_num(full(q["z"])); hill = z >= 200; F = dict(low=full(ns.share(L["all"], need=20)), hid=full(ns.share(L["all"], 2, need=20))); D = fields(q, full); low_snow = np.nan_to_num(D["snow"], nan=9) <= cd.SNOW; ky = lambda c: c.lat.between(30, 33) & c.lon.between(129, 131); lat = sj.N - (np.arange(sj.NR) + .5) * sj.D; lon = sj.W + (np.arange(sj.NC) + .5) * sj.D; K = np.zeros(z.shape, bool); K[np.ix_((lat > KYB[0]) & (lat < KYB[1]), (lon > KYB[2]) & (lon < KYB[3]))] = True; ver = {}  # noqa: E731
    n = L["all"][:, 1]; o = ["# 冬半年（11〜4月）の夜の低い雲（午前1時40分ごろ）：4つの確かめ", "", "手順と決まり：docs/COLDSEASON_PLAN.md（判定の規則はV1.9と同じ。冬に合わせた変更なし）", "", f"{nm.MONTHS[0]}〜{nm.MONTHS[-1]}の11〜4月。画素あたりの観測回数の中央値 {np.median(n.sum(0)):.0f}（11〜4月の月ごと {'、'.join(str(int(np.median(x))) for x in n)}）。値のある画素 {100 * np.isfinite(F['low'][z > 0]).mean():.0f}%", ""]
    k0 = len(o); c1, r1 = ns.airports(o); o[k0:] = [x.replace("5〜10月", "11〜4月") for x in o[k0:]]; ver["airport"], ver["airport_ratio"] = c1, round(r1, 3); print("\n".join(o), flush=True); k0 = len(o)
    # observers at 03:00
    s, M = cd.stations((9, 15)); s3, M3 = cd.stations((3,)); s = s3.rename(columns=dict(Tc="T3")).merge(s[["STATION", "Tc"]], on="STATION", how="left"); P = s[["lat", "lon"]].to_numpy()
    for a, b in (("l", D["cold"]), ("h", D["cold_high"]), ("sn", D["snow"]), ("nl", F["low"]), ("nh", F["hid"])): s[a] = km.sample(b, P)
    n0 = len(s); s = s[s.T3.notna() & s.nl.notna()].reset_index(drop=True)
    for tag, u in (("昼の値もある地点（雪の印5%以下、条件）", s[(s.sn <= cd.SNOW) & s.l.notna() & s.Tc.notna()].reset_index(drop=True)), ("雪の多い所も含む全地点（夜の値だけで）", s)):
        P = u[["lat", "lon"]].to_numpy(); zz = u.z.to_numpy(); T = u.T3.to_numpy(); one = np.ones(len(u)); N0, N1, co, far = cd.total(P, zz, u.nl.to_numpy(), u.nh.to_numpy(), T, km); box = np.array([f"{int(a)}_{int(b)}" for a, b in P]); kyu = (u.lat.between(30, 34) & u.lon.between(129, 132.2)).to_numpy(); G = {"全国": one > 0, "九州（北緯30〜34度）": kyu, "標高400 m以上": zz >= 400, "南西諸島": (u.lat < 30).to_numpy(), "ほか": ~kyu & (u.lat >= 30).to_numpy()}; V = {}; main = "条件" in tag
        if main: _, S, cday, _ = cd.total(P, zz, u.l.to_numpy(), u.h.to_numpy(), u.Tc.to_numpy(), km); sh = T - S; nat = np.array([sh[far[i]].mean() for i in range(len(u))]); V["冬の昼の総量＋全国共通の差"] = np.clip(S + nat, 0, 1); V["冬の昼の総量＋まわりの地点の差の補間"] = np.clip(S + nat + km.field(P, sh - nat, one, 75, 1), 0, 1)
        nt_ = np.array([T[far[i]].mean() for i in range(len(u))]); V["衛星なし：まわりの地点の目視の補間"] = np.clip(nt_ + km.field(P, T - T.mean(), one, 75, 1), 0, 1); V["夜の地図（標高の式だけ）"] = N0; V["**夜の地図（まわりの地点で合わせる）**"] = N1; o += [f"## 2. 気象台の目視（3時、11〜4月）：{tag}", "", f"地点 {len(u)}。目視の下層雲量の平均：夜 {100 * T.mean():.1f}%" + (f"、昼 {100 * u.Tc.mean():.1f}%" if main else "") + f"。夜に見えた低い雲 {100 * u.nl.mean():.1f}%、隠れた {100 * u.nh.mean():.1f}%。隠れた時刻の補正の割合：{co[0]:.3f} ＋ {co[1]:+.3f}×標高km", "", "|方法|" + "|".join(f"{a}（{int(m.sum())}）" for a, m in G.items()) + "|地点間の相関|", "|---|" + "---:|" * (len(G) + 1)]
        for a, v in V.items(): o.append(f"|{a}|" + "|".join((f"{100 * abs(v - T)[m].mean():.2f}（{100 * (v - T)[m].mean():+.1f}）" if m.any() else "—") for m in G.values()) + f"|{np.corrcoef(v, T)[0, 1]:.2f}|")
        o += ["", "誤差の平均（かっこ内はずれ）、ポイント。", ""]
        for a, v in list(V.items())[:-2]: b = ns.boot(100 * (abs(N1 - T) - abs(v - T)), box, rng); kb = ns.boot(100 * (abs(N1 - T) - abs(v - T))[kyu], box[kyu], rng); o.append(f"- 夜の地図 − {a}：**{b[0]:+.2f}（{b[1]:+.2f}〜{b[2]:+.2f}）**、九州 {kb[0]:+.2f}（{kb[1]:+.2f}〜{kb[2]:+.2f}）"); ver.setdefault("observers", bool(b[2] < 0)); ver.setdefault("obs", []).append([a, *[round(x, 2) for x in b]])
        o.append("")
        if main: do, ds = T - u.Tc.to_numpy(), ((u.nl + .6 * u.nh) - (u.l + .6 * u.h)).to_numpy(); o += [f"「夜−昼」の差（目視と衛星、地点間）の相関 {np.corrcoef(do, ds)[0, 1]:.2f}。目視の平均 {100 * do.mean():+.1f}（SD {100 * do.std():.1f}）、衛星 {100 * ds.mean():+.1f}（SD {100 * ds.std():.1f}）ポイント。", "", f"条件（冬の昼の総量＋全国共通の差に勝つ）→ **{'満たす' if ver['observers'] else '満たさない'}**", ""]
    print("\n".join(o[k0:]), flush=True); k0 = len(o)
    a, b = (full(ns.share(L[h], need=10)) for h in "AB"); R = ns.cells(a, b, z, hill); R2 = ns.cells(a, b, z, hill & low_snow); c3 = bool(R2.r.median() >= .5 and (R2.r > 0).mean() >= .8); ver["dates"] = c3; Dd = ns.cells(F["low"], D["cold"], z, hill & low_snow); Dw = ns.cells(F["low"], D["warm"], z, hill & low_snow); o += ["## 3. 再現性（日付の2組、「同じ標高での差」、標高200 m以上）", "", f"雪の印5%以下の画素：1度区画 {len(R2)}、相関の中央値 **{R2.r.median():.2f}**（四分位 {R2.r.quantile(.25):.2f}〜{R2.r.quantile(.75):.2f}）、正の区画 {100 * (R2.r > 0).mean():.0f}%。九州の{int(ky(R2).sum())}区画 {R2[ky(R2)].r.median():.2f} → **{'満たす' if c3 else '満たさない'}**", f"雪の多い所も含む全画素：区画 {len(R)}、{R.r.median():.2f}、正 {100 * (R.r > 0).mean():.0f}%", f"参考：冬の夜と冬の昼の模様の相関 {Dd.r.median():.2f}（九州 {Dd[ky(Dd)].r.median():.2f}）。模様のSDは夜 {100 * Dd.sa.median():.1f}、昼 {100 * Dd.sb.median():.1f} ポイント", ""]
    mo = {k: L[k].astype(np.float32) for k in ("moon", "moon2023", "moonA", "moonB", "fullall", "fullA", "fullB")}; al = mo["moon"] + mo["moon2023"]; fr = lambda t, i, need: full(np.where(t[0] >= need, t[i] / np.maximum(t[0], 1), np.nan)); T4 = {}  # noqa: E731
    for n_, t, need, use in (("条件：雪の印5%以下", al, 40, low_snow), ("雪の多い所も含む", al, 40, np.ones(z.shape, bool)), ("満月に近い晩だけ、雪の印5%以下（参考）", mo["fullall"], 25, low_snow)): X = ns.cells(fr(t, 1, need), fr(t, 2, need), z, hill & use); T4[n_] = X
    X = T4["条件：雪の印5%以下"]; c4 = bool(len(X) and X.r.mean() >= .5 and (X.r > 0).mean() >= .8); ver["moon"] = c4; zz = q["z"]; sn = D["snow"][q["i"], q["j"]]; hit = lambda m: (al[3][m].sum() / al[2][m].sum(), (al[1] - al[3])[m].sum() / (al[0] - al[2])[m].sum(), al[1][m].sum() / al[0][m].sum(), al[2][m].sum() / al[0][m].sum()); o += ["## 4. 月明かり（同じ晩の別の原理の画像）", "", f"画素あたりの回数の中央値 {np.median(al[0]):.0f}。", "", "|画素|区画|相関の平均|四分位|正の区画|九州の平均|", "|---|---:|---:|---|---:|---:|", *(f"|{n_}|{len(X)}|**{X.r.mean():.2f}**|{X.r.quantile(.25):.2f}〜{X.r.quantile(.75):.2f}|{100 * (X.r > 0).mean():.0f}%|{X[ky(X)].r.mean():.2f}|" for n_, X in T4.items() if len(X)), "", "|標高（雪の印5%以下）|明るい時に低い雲とした割合|暗い時に低い雲とした割合|低い雲の割合|明るい割合|", "|---|---:|---:|---:|---:|", *("|{}|{:.2f}|{:.2f}|{:.2f}|{:.2f}|".format(n_, *hit(m & (np.nan_to_num(sn, nan=9) <= cd.SNOW))) for n_, m in (("400 m未満", zz < 400), ("400〜1,000 m", (zz >= 400) & (zz < 1000)), ("1,000 m以上", zz >= 1000))), "", f"→ **{'満たす' if c4 else '満たさない'}**", ""]  # noqa: E731
    ok = [ver[k] for k in ("airport", "observers", "dates", "moon")]; o += ["## 判定（夜）", "", f"1 空港 {'○' if ok[0] else '×'}、2 目視 {'○' if ok[1] else '×'}、3 再現性 {'○' if ok[2] else '×'}、4 月明かり {'○' if ok[3] else '×'} → **{'4つとも満たす' if all(ok) else '満たさない'}**", ""]
    # snow left in the daytime map: day minus night by the snow mark, at the same elevation and in the same 1-degree cell
    dn = D["cold"] - F["low"]; I, J = np.nonzero(np.isfinite(dn) & np.isfinite(D["snow"]) & (z > 0)); zc, sc_ = z[I, J], D["snow"][I, J]; key = pd.DataFrame(dict(c=(I // 200) * 1000 + J // 200, b=(zc // 200).astype(int), k=np.digitize(sc_, [.005, .02, .05, .10, .20]), d=100 * dn[I, J], ky=K[I, J], z=zc)); g = key.groupby(["c", "b", "k"]).d.agg(["mean", "size"]).reset_index(); r0 = g[g.k == 0].rename(columns=dict(mean="m0", size="n0"))[["c", "b", "m0", "n0"]]; j = g[g.k > 0].merge(r0, on=["c", "b"]); j = j[(j["size"] >= 30) & (j.n0 >= 30)]; j["x"] = j["mean"] - j.m0; o += ["## 昼の地図に残る雪の確かめ：「昼−夜」の低い雲の差（11〜4月）を、雪の印がほとんどない（0.5%未満）同じ区画・同じ標高帯の画素と比べる", "", "|雪の印（最大月）|比べた組（区画×200 m標高帯）|「昼−夜」の差の増え方（ポイント）|四分位|", "|---|---:|---:|---|"]
    for k_, t in ((1, "0.5〜2%"), (2, "2〜5%"), (3, "5〜10%"), (4, "10〜20%"), (5, "20%以上")): x = j[j.k == k_]; o.append(f"|{t}|{len(x)}|{np.average(x.x, weights=np.minimum(x['size'], 2000)):+.1f}|{x.x.quantile(.25):+.1f}〜{x.x.quantile(.75):+.1f}|" if len(x) else f"|{t}|0|—|—|")
    o += ["", "九州の標高ごと（雪の印5%以下）", "", "|標高|画素|冬の昼|冬の夜|昼−夜|夏の昼|雪の印の中央値|", "|---|---:|---:|---:|---:|---:|---:|"]
    for a_, b_ in BANDS: m = K & low_snow & (z >= max(a_, 1)) & (z < b_) & np.isfinite(dn); o.append(f"|{a_}〜{b_} m|{int(m.sum())}|{100 * D['cold'][m].mean():.1f}|{100 * F['low'][m].mean():.1f}|{100 * dn[m].mean():+.1f}|{100 * D['warm'][m].mean():.1f}|{100 * np.median(D['snow'][m]):.1f}%|") if m.sum() > 30 else None
    al12 = L["all"].astype(np.float32); C, _ = cd.load(); o += ["", "九州の標高1,000 m以上と400〜800 m、月ごとの「昼−夜」（雪が残っていれば、1〜2月の高い所だけ大きくなる）", "", "|標高|" + "|".join(f"{m}月" for m in cd.CM) + "|", "|---|" + "---:|" * 6]; kp = K[q["i"], q["j"]] & (np.nan_to_num(sn, nan=9) <= cd.SNOW)
    for t, m in (("400〜800 m", kp & (zz >= 400) & (zz < 800)), ("1,000 m以上", kp & (zz >= 1000)), ("1,400 m以上", kp & (zz >= 1400))): o.append(f"|{t}（{int(m.sum())}画素）|" + "|".join(f"{100 * ((C[c - 1, 0] / np.maximum(C[c - 1, 1], 1))[m].mean() - (al12[i, 0] / np.maximum(al12[i, 1], 1))[m].mean()):+.1f}" for i, c in enumerate(cd.CM)) + "|")
    Path("res").mkdir(exist_ok=True); R2.round(3).to_csv("res/cells_dates.csv", index=False); X.round(3).to_csv("res/cells_moon.csv", index=False); json.dump(ver, open("res/verdict_night.json", "w"), ensure_ascii=False, default=float); Path("res/README.md").write_text("\n".join(o) + "\n"); print("\n".join(o[k0:]))


def months():
    """The monthly test of V1.9 (years against years, observers at 03:00) for November-April."""
    import re, kyushu_month as km, synop_score as ss
    s, _ = cd.stations((3,)); s["ky"] = s.lat.between(30, 34) & s.lon.between(129, 132.2); s["isl"] = s.lat < 30; km.setup = lambda: (None, s); old = ss.coded
    def coded(pat): d = old("oc/**/oc_*.pkl"); d["m"] = nm.pm(d.m.to_numpy()); return d
    ss.coded = coded; ns.months(); f = Path("pv/README_months.md"); t = f.read_text().replace("# 夜の月ごとの地図", "# 冬半年（11〜4月）の夜の月ごとの地図").replace("5〜10月", "11〜4月").replace("docs/NIGHT_PLAN.md の「月ごとの夜の地図」", "docs/COLDSEASON_PLAN.md（V1.9の夜の月ごとの地図と同じ手順）"); t = re.sub(r"\|(\d+)月\|", lambda m: f"|{(int(m[1]) + 5) % 12 + 1}月|", t); Path("res").mkdir(exist_ok=True); Path("res/README_months.md").write_text(t); print(t)


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
