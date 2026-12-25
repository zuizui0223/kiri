"""Public cloud data (EarthEnv) versus kiri (Sentinel-2 20 m, MCI 90 m) on the mountain truth panels.

Protocol: docs/PUBLIC_BENCHMARK_PLAN.md. Run from the frozen MCI checkout (PYTHONPATH=frozen). Outputs carry no coordinates.
"""
from __future__ import annotations

import argparse
import glob
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

EPS = 1e-4
PRED = {"earthenv": "EarthEnv cloud 1 km", "s2": "kiri Sentinel-2 cloud 20 m", "mci": "kiri MCI 90 m"}


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-np.asarray(x, float)))


# ------------------------------------------------------------------ panels
def panels(inv: Path) -> dict[str, pd.DataFrame]:
    rel = pd.read_csv(inv / "relief.csv", dtype={"key": str})
    jst = pd.read_csv(inv / "jma/jma_stations.csv")
    jin = pd.read_csv(inv / "summary/jma_inventory.csv")
    j = jin.merge(jst[["block_no", "lat", "lon"]], on="block_no")
    j = j.assign(site=j.block_no.astype(str), isd=j.block_no.astype(str) + "099999", group="JP", y=j.fog_days_mean / 365.0)
    ist = pd.read_csv(inv / "isd/isd_stations.csv", dtype={"sid": str})
    iin = pd.read_csv(inv / "summary/isd_inventory.csv", dtype={"sid": str})
    cst = pd.read_csv(inv / "codis/codis_stations.csv", dtype={"sid": str})
    cin = pd.read_csv(inv / "summary/codis_inventory.csv", dtype={"sid": str})
    jp = iin.merge(ist[["sid", "lat", "lon"]], on="sid").assign(group="JP", isd=lambda d: d.sid)
    tw = cin.merge(cst[["sid", "lat", "lon"]], on="sid").assign(group="TW", isd="")
    out = {
        "A_fog_days_mountain": j[j.usable],
        "B_hourly_fog": pd.concat([jp[jp.usable_vis_a1], tw[tw.usable]]).assign(y=lambda d: d.fog_pct / 100),
        "C_rh98": pd.concat([jp[jp.usable_rh], tw[tw.usable]]).assign(y=lambda d: d.rh98_pct / 100),
        "D_fog_days_all_jma": j[j.years >= 5],
    }
    for k, d in out.items():
        d = d.copy()
        if "site" not in d:
            d["site"] = d.sid
        d["contact"] = (d.rise5 >= 300).fillna(False).astype(bool)
        out[k] = d.dropna(subset=["y", "lat", "lon", "elev"])[["site", "isd", "name", "group", "lat", "lon", "elev",
                                                               "rise5", "contact", "y"]].reset_index(drop=True)
    return out


# ------------------------------------------------------------------ predictors
def earthenv_at(lon, lat) -> tuple[np.ndarray, str]:
    """Annual mean of the 12 EarthEnv monthly cloud frequencies (authors' figshare deposit 10.6084/m9.figshare.1531955)."""
    import rasterio as rio
    import requests
    files = requests.get("https://api.figshare.com/v2/articles/1531955/files?page_size=100", timeout=60).json()
    monthly = sorted((f for f in files if re.fullmatch(r"MCD09_mean_\d\d\.tif", f["name"])), key=lambda f: f["name"])
    print("EARTHENV files", [f["name"] for f in files], flush=True)
    if len(monthly) != 12:
        return np.full(len(lon), np.nan), ""
    import time
    vals = []
    tmp = Path("ee_tmp.tif")
    for f in monthly:
        for k in range(3):
            try:            # striped 1 x 43200 GeoTIFF: range reads fail, so fetch each month whole, sample, delete
                t0 = time.time()
                with requests.get(f["download_url"], stream=True, timeout=(30, 600)) as r:
                    r.raise_for_status()
                    with open(tmp, "wb") as fh:
                        for chunk in r.iter_content(2 ** 22):
                            fh.write(chunk)
                if tmp.stat().st_size != f["size"]:
                    raise IOError(f"size {tmp.stat().st_size} != {f['size']}")
                with rio.open(tmp) as src:
                    if not vals:
                        print("EARTHENV meta", src.crs, src.width, src.height, src.dtypes[0], src.nodata, flush=True)
                    v = np.array([x[0] for x in src.sample(list(zip(lon, lat)))], float)
                    if src.nodata is not None:
                        v[v == src.nodata] = np.nan
                vals.append(v)
                print("EARTHENV ok", f["name"], f"{time.time() - t0:.0f}s", flush=True)
                break
            except Exception as e:  # noqa: BLE001
                print("EARTHENV_FAIL", f["name"], str(e)[:160], flush=True)
                if k == 2:
                    return np.full(len(lon), np.nan), ""
            finally:
                tmp.unlink(missing_ok=True)
    v = np.nanmean(np.vstack(vals), axis=0)
    med = np.nanmedian(v)
    scale = 10000.0 if med > 100 else (100.0 if med > 1 else 1.0)
    print("EARTHENV raw median", med, "scale", scale, flush=True)
    return v / scale, "figshare 10.6084/m9.figshare.1531955 (mean of MCD09_mean_01..12)"


def s2_freq(match_dir: Path) -> pd.Series:
    fs = sorted(match_dir.rglob("matches_*.csv.gz"))
    if not fs:
        return pd.Series(dtype=float)
    d = pd.concat([pd.read_csv(f, dtype={"sid": str}, usecols=["sid", "px_valid", "px_cloud"]) for f in fs])
    d = d[d.px_valid == 1]
    g = d.groupby("sid").px_cloud.agg(["mean", "size"])
    return g["mean"][g["size"] >= 50]


# ------------------------------------------------------------------ scoring
def loo(d: pd.DataFrame, x: str | None) -> np.ndarray:
    groups = sorted(d.group.unique())
    cols = [np.ones(len(d))]
    if x == "elev":
        cols.append(d.elev.to_numpy(float) / 1000)
    elif x is not None:
        cols.append(logit(d[x].to_numpy(float)))
    cols += [(d.group == g).to_numpy(float) for g in groups[1:]]
    X, y = np.column_stack(cols), logit(d.y.to_numpy(float))
    pred = np.full(len(d), np.nan)
    for i in range(len(d)):
        tr = np.arange(len(d)) != i
        keep = X[tr].any(0)
        keep[0] = True
        b, *_ = np.linalg.lstsq(X[tr][:, keep], y[tr], rcond=None)
        pred[i] = expit(X[i, keep] @ b)
    return pred


def rho_ci(a, b, n=10000, seed=0):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = spearmanr(a, b)[0]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        if np.unique(a[i]).size > 2 and np.unique(b[i]).size > 2:
            bs.append(spearmanr(a[i], b[i])[0])
    return float(r), *np.nanpercentile(bs, [2.5, 97.5])


def score_panel(name: str, d: pd.DataFrame, preds: list[str], unit: float, loo_ok: bool) -> list[dict]:
    rows = []
    for x in [None, "elev"] + preds:
        lab = {None: "constant", "elev": "elevation only"}.get(x, PRED.get(x, x))
        row = dict(panel=name, predictor=lab, n=len(d), n_contact=int(d.contact.sum()))
        if x not in (None,):
            v = d[x] if x != "elev" else d.elev
            row["spearman"], row["ci_lo"], row["ci_hi"] = rho_ci(v, d.y)
        if loo_ok:
            p = loo(d, x)
            err = np.abs(p - d.y.to_numpy(float)) * unit
            c = d.contact.to_numpy(bool)
            row["mae_contact"] = float(err[c].mean()) if c.any() else np.nan
            row["mae_all"] = float(err.mean())
        rows.append(row)
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--inv", type=Path, default=Path("inv"))
    p.add_argument("--s2", type=Path, default=Path("s2m"))
    p.add_argument("--acc", type=Path, default=Path("acc"))
    p.add_argument("--out", type=Path, default=Path("res"))
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    from scripts.mci_pilot import load_climatology, point_layers   # frozen code
    for f in glob.glob(str(a.acc / "**/*.npz"), recursive=True):
        if Path(f).parent != a.acc:
            shutil.move(f, a.acc / Path(f).name)
    clim = load_climatology(str(a.acc))
    s2 = s2_freq(a.s2)
    print("S2 stations with ≥ 50 valid scenes", len(s2), flush=True)
    P = panels(a.inv)
    pts = pd.concat(P.values()).drop_duplicates("site")
    ev, src_used = earthenv_at(pts.lon.to_numpy(float), pts.lat.to_numpy(float))
    ee = pd.Series(ev, index=pts.site.to_numpy())
    lines = ["# Public cloud data versus kiri on mountain truth", "",
             "Protocol: docs/PUBLIC_BENCHMARK_PLAN.md (fixed before computing). Spearman with 95% site-bootstrap interval; "
             "leave-one-site-out calibration logit(y) = a + b·logit(x) (+ country intercept). MAE: panel A and D days per year, "
             "B and C percentage points. 'Common set' = sites where every predictor is available.", ""]
    allrows = []
    for name, d in P.items():
        d = d.copy()
        d["mci"] = np.asarray(point_layers(clim, d.lon.to_numpy(float), d.lat.to_numpy(float),
                                           d.elev.to_numpy(float))["cif_annual"], float)
        d["earthenv"] = d.site.map(ee)
        d["s2"] = d.isd.map(s2) if len(s2) else np.nan
        unit = 365.0 if name[0] in "AD" else 100.0
        d.drop(columns=["lat", "lon"]).to_csv(a.out / f"{name}_sites.csv", index=False)
        avail = [x for x in ("earthenv", "s2", "mci") if d[x].notna().sum() >= 5]
        common = d.dropna(subset=avail)
        loo_ok = name[0] != "D"
        rows = score_panel(name + " (common set)", common, avail, unit, loo_ok)
        for x in avail:
            own = d.dropna(subset=[x])
            if len(own) != len(common):
                rows += [r for r in score_panel(name + f" ({x} own set)", own, [x], unit, loo_ok) if r["predictor"] == PRED[x]]
        allrows += rows
        lines += [f"## {name}", "", f"Sites {len(d)}; common set {len(common)} (contact {int(common.contact.sum())}); "
                  f"available: " + ", ".join(f"{PRED[x]} {int(d[x].notna().sum())}" for x in ('earthenv', 's2', 'mci')), "",
                  "|Set|Predictor|n|Spearman (95% CI)|MAE contact|MAE all|", "|---|---|---:|---|---:|---:|"]
        for r in rows:
            sp = f"{r['spearman']:.2f} ({r['ci_lo']:.2f} to {r['ci_hi']:.2f})" if "spearman" in r else "—"
            lines.append(f"|{r['panel'].split('(')[1].rstrip(')')}|{r['predictor']}|{r['n']}|{sp}|"
                         f"{r.get('mae_contact', np.nan):.2f}|{r.get('mae_all', np.nan):.2f}|")
        lines.append("")
    pd.DataFrame(allrows).to_csv(a.out / "scores.csv", index=False)
    lines += [f"EarthEnv source: {src_used or 'unavailable'}.", ""]
    (a.out / "README.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
