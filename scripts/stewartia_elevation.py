"""Tighter elevation checks of the Stewartia summer-cloud differences (protocol: docs/STEWARTIA_ELEVATION_PLAN.md).

Uses the per-record values of run 51466655187 (val-s2-*, val-modis). Aggregates only; coordinates are never written.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stewartia_species as ss  # noqa: E402
import stewartia_validation as sv  # noqa: E402

SP, PAIRS, KEYS = ss.SP, ss.PAIRS, list(ss.SP)
LAB = {pr: f"{SP[pr[0]]}−{SP[pr[1]]}" for pr in PAIRS}
VARS = {"v60_jja": "S2 夏", "ee_jja": "MODIS 夏", "v60_djf": "S2 冬（参考）"}


def load():
    d = ss.records()
    s2 = pd.concat([pd.read_csv(f) for f in glob.glob("val/**/s2_*.csv", recursive=True)]).drop(columns=["tile"])
    ee = pd.read_csv(glob.glob("val/**/modis.csv", recursive=True)[0])
    return d.merge(s2, on="key", how="left").merge(ee, on="key", how="left")


def boot_ols(Xt, yt, blk, n=ss.NBOOT):
    p = Xt.shape[1]
    ub, bi = np.unique(blk, return_inverse=True)
    A = np.zeros((len(ub), p, p))
    c = np.zeros((len(ub), p))
    np.add.at(A, bi, Xt[:, :, None] * Xt[:, None, :])
    np.add.at(c, bi, Xt * yt[:, None])
    beta = np.linalg.solve(A.sum(0), c.sum(0))
    W = ss.block_weights(len(ub), n)
    AA = np.einsum("rb,bij->rij", W, A)
    cc = W @ c
    ok = np.linalg.cond(AA) < 1e8
    bb = np.full((n, p), np.nan)
    bb[ok] = np.linalg.solve(AA[ok], cc[ok][..., None])[..., 0]
    return beta, bb, len(ub)


def fe_slope(s, var, min_n=4):
    """Species contrasts after removing a block-specific intercept and linear elevation slope."""
    t = s.dropna(subset=[var, "z60"])
    t = t[t.groupby("block")[var].transform("size") >= min_n]
    X = np.column_stack([(t.species == KEYS[1]), (t.species == KEYS[2])]).astype(float)
    y = t[var].to_numpy(float)
    z = t.z60.to_numpy(float) / 1000.0
    blk = t.block.to_numpy()
    Xr, yr = np.empty_like(X), np.empty_like(y)
    for b in np.unique(blk):
        i = blk == b
        Z = np.column_stack([np.ones(i.sum()), z[i]])
        P = Z @ np.linalg.pinv(Z)
        Xr[i] = X[i] - P @ X[i]
        yr[i] = y[i] - P @ y[i]
    beta, bb, nb = boot_ols(Xr, yr, blk)
    con = lambda v: {(KEYS[0], KEYS[1]): -v[..., 0], (KEYS[0], KEYS[2]): -v[..., 1], (KEYS[1], KEYS[2]): v[..., 0] - v[..., 1]}  # noqa: E731
    pt, bs = con(beta), con(bb)
    out = {}
    for pr in PAIRS:
        lo, hi, p = sv.q(bs[pr])
        out[pr] = dict(est=float(pt[pr]), lo=lo, hi=hi, p=p, n=int(len(t)), blocks=nb)
    return out


def pair_match(s, a, b, var, ztol, dmax_km=None):
    """For each record of b: mean over matched records of a (same block, or within dmax_km) with |dz| <= ztol of (va - vb)."""
    t = s.dropna(subset=[var, "z60"])
    A, B = t[t.species == a], t[t.species == b]
    dz = A.z60.to_numpy()[:, None] - B.z60.to_numpy()[None, :]
    m = np.abs(dz) <= ztol
    if dmax_km is None:
        m &= A.block.to_numpy()[:, None] == B.block.to_numpy()[None, :]
    else:
        la1, lo1 = np.radians(A.lat.to_numpy())[:, None], np.radians(A.lon.to_numpy())[:, None]
        la2, lo2 = np.radians(B.lat.to_numpy())[None, :], np.radians(B.lon.to_numpy())[None, :]
        h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
        m &= 2 * 6371 * np.arcsin(np.sqrt(h)) <= dmax_km
    cnt = m.sum(0)
    ok = cnt > 0
    if ok.sum() < 5:
        return dict(anchors=int(ok.sum()), est=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    va, vb = A[var].to_numpy(), B[var].to_numpy()
    dd = (m * va[:, None]).sum(0)[ok] / cnt[ok] - vb[ok]
    dzz = (m * dz).sum(0)[ok] / cnt[ok]
    ub, bi = np.unique(B.block.to_numpy()[ok], return_inverse=True)
    W = ss.block_weights(len(ub))
    bs = (W @ np.bincount(bi, dd, len(ub))) / (W @ np.bincount(bi, minlength=len(ub)))
    lo, hi, p = sv.q(bs)
    return dict(anchors=int(ok.sum()), blocks=int(len(ub)), est=float(dd.mean()), lo=lo, hi=hi, p=p,
                dz=float(dzz.mean()), absdz=float(np.abs(dzz).mean()))


def main():
    out = Path("res")
    out.mkdir(exist_ok=True)
    d = load()
    print("records", len(d), {v: int(d[v].notna().sum()) for v in VARS}, flush=True)
    slope = sv.fe_reg(d, "v60_jja", elev=True)["slope_per_100m_at_800m"] / 100.0      # per metre
    rep = dict(slope_per_m=slope)
    md = ["# 標高との交絡をさらに詰める", "",
          "手順：docs/STEWARTIA_ELEVATION_PLAN.md（計算前に固定）。差はA−B、負＝Aの方が雲が少ない。区間は50 km区画のブートストラップ95%。", ""]
    for v, vl in VARS.items():
        md += [f"## {vl}", "", "|組|E1 100 m帯（層）|E1 50 m帯（層）|E2a 同区画・±25 m（対、平均標高差）|E2b 10 km・±50 m（対、平均標高差）|E4 区画ごとの傾き|",
               "|---|---|---|---|---|---|"]
        e4 = fe_slope(d, v)
        for pr in PAIRS:
            r1 = sv.strat(d.assign(band=np.floor(d.z60 / 100)), *pr, v)
            r2 = sv.strat(d.assign(band=np.floor(d.z60 / 50)), *pr, v)
            ra, rb = pair_match(d, *pr, v, 25), pair_match(d, *pr, v, 50, dmax_km=10)
            rep.setdefault(v, {})[LAB[pr]] = dict(e1_100=r1, e1_50=r2, e2a=ra, e2b=rb, e4=e4[pr])

            def pm(r):
                return f"{sv.fmt(r)}（{r['anchors']}、{r['dz']:+.0f} m）" if np.isfinite(r["est"]) else f"–（{r['anchors']}）"
            md.append(f"|{LAB[pr]}|{sv.fmt(r1)}（{r1['strata']}）|{sv.fmt(r2)}（{r2['strata']}）|{pm(ra)}|{pm(rb)}|{sv.fmt(e4[pr])}|")
        md.append("")
    md += ["## E3 層の中に残る標高差（A−B）と、それが生む夏の雲の差", "",
           f"区画内の標高の効き：100 mあたり {slope * 100:+.4f}", "", "|組|200 m帯|100 m帯|50 m帯|", "|---|---|---|---|"]
    for pr in PAIRS:
        cells = []
        for w in (200, 100, 50):
            r = sv.strat(d.assign(band=np.floor(d.z60 / w)), *pr, "z60")
            rep.setdefault("E3", {}).setdefault(LAB[pr], {})[w] = r
            cells.append(f"{r['est']:+.0f} m（{r['lo']:+.0f}〜{r['hi']:+.0f}）→ 雲 {r['est'] * slope:+.4f}" if np.isfinite(r["est"]) else "–")
        md.append(f"|{LAB[pr]}|" + "|".join(cells) + "|")
    nh = rep["v60_jja"][LAB[PAIRS[0]]]
    ok = all(sv.neg(nh[k]) for k in ("e1_100", "e1_50", "e2a", "e4"))
    md += ["", "## 判定（ナツツバキ−ヒメシャラ、S2夏）", "",
           "E1（100 m・50 m）・E2a・E4のすべてで区間が0未満：" + ("**満たす → 標高の交絡では説明できない**" if ok else "**満たさない**"), ""]
    rep["verdict_natsu_hime"] = bool(ok)
    (out / "README.md").write_text("\n".join(md) + "\n")
    json.dump(rep, open(out / "elevation.json", "w"), ensure_ascii=False, indent=1,
              default=lambda o: float(o) if np.isscalar(o) else str(o))
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
