"""Positive control: can the kiri cloud layers detect fog/humidity-dependent taxa? (docs/FOG_TAXA_PLAN.md)

  probe              GBIF taxon keys and Japanese record counts
  fetch              GBIF records -> fog_rec/records.csv (coordinates: Actions artifact only)
  s2 --chunk i/n     S2 seasonal cloud, 60 m elevation and topographic position for every record inside each tile
  clim               MODIS (EarthEnv) and CHELSA V2.1 at the records
  stats              T1-T4 (MCI from the frozen code); aggregates only
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

API = "https://api.gbif.org/v1"
NAMES = {"Hymenophyllaceae": ("FAMILY", "Plantae"), "Polypodiopsida": ("CLASS", "Plantae"),
         "Usnea": ("GENUS", "Fungi"), "Parmeliaceae": ("FAMILY", "Fungi"), "Dryopteridaceae": ("FAMILY", "Plantae")}
HYMENO, POLYPOD, USNEA, PARMEL = 2372, 7228684, 2605982, 8305
PAIRS = {"fern": "コケシノブ科 対 ほかのシダ", "lichen": "サルオガセ属 対 ほかのウメノキゴケ科"}
STEW = {5528315: "pseudocamellia", 5528333: "monadelpha", 5528305: "serrata"}
BAD_ISSUES = {"ZERO_COORDINATE", "COUNTRY_COORDINATE_MISMATCH", "COORDINATE_INVALID", "COORDINATE_OUT_OF_RANGE"}
CLIM = ["tas_jja", "tas_djf", "pr_jja", "pr_djf"]
CLOUD = {"v60_jja": "S2夏（kiri）", "mci_annual": "MCI年（kiri）", "ee_jja": "MODIS夏（公開）", "mci_jja": "MCI夏（kiri）",
         "v60_djf": "S2冬（参考）"}
PRIMARY = ["v60_jja", "mci_annual", "ee_jja"]
SRC_RUN = "50450289907"
NBOOT = 10000
RNG = np.random.default_rng(20261224)


def get(path, **params):
    """Polite GBIF call: sequential, short pause, long back-off on 429 (honours Retry-After)."""
    for k in range(10):
        try:
            time.sleep(0.4)
            r = requests.get(f"{API}/{path}", params=params, timeout=(15, 120))
            if r.status_code == 429:
                wait = float(r.headers.get("Retry-After", 0) or 0) or 20 * (k + 1)
                print("GBIF 429, waiting", wait, flush=True)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except requests.HTTPError:
            raise
        except Exception as e:  # noqa: BLE001
            print("GBIF retry", k, type(e).__name__, params.get("offset"), flush=True)
            if k == 9:
                raise
            time.sleep(10 * (k + 1))
    raise RuntimeError("GBIF: too many 429 responses")


def probe():
    for name, (rank, kingdom) in NAMES.items():
        m = get("species/match", name=name, rank=rank, kingdom=kingdom, strict="true")
        base = dict(country="JP", hasCoordinate="true", hasGeospatialIssue="false", taxonKey=m.get("usageKey"), limit=0)
        print(name, m.get("usageKey"), get("occurrence/search", **base)["count"], flush=True)


# ------------------------------------------------------------------ fetch
BASE = dict(country="JP", hasCoordinate="true", hasGeospatialIssue="false")


def partitions(taxon):
    """Lat/lon boxes over Japan with <= 10,000 records each (deep offsets are very slow and stop at 100,000)."""
    out, stack = [], [(a, a + 1.0, 122.0, 154.0) for a in np.arange(20.0, 46.0, 1.0)]
    while stack:
        a, b, c, d = stack.pop()
        n = get("occurrence/search", decimalLatitude=f"{a},{b}", decimalLongitude=f"{c},{d}", limit=0, taxonKey=taxon, **BASE)["count"]
        if n == 0:
            continue
        if n > 10000 and max(b - a, d - c) > 0.02:
            if d - c >= b - a:
                stack += [(a, b, c, (c + d) / 2), (a, b, (c + d) / 2, d)]
            else:
                stack += [(a, (a + b) / 2, c, d), ((a + b) / 2, b, c, d)]
        else:
            out.append(((a, b, c, d), n))
    return out


def keep(x):
    return (x.get("decimalLatitude") is not None and x.get("occurrenceStatus") in {"PRESENT", "DETECTED"}
            and x.get("basisOfRecord") not in {"LIVING_SPECIMEN", "FOSSIL_SPECIMEN"}
            and not BAD_ISSUES.intersection(x.get("issues", []))
            and (x.get("establishmentMeans") or "").upper() not in {"MANAGED", "INTRODUCED", "INVASIVE", "NATURALISED", "CULTIVATED"})


def page(taxon, box, off):
    a, b, c, d = box
    res = get("occurrence/search", decimalLatitude=f"{a},{b}", decimalLongitude=f"{c},{d}", limit=300, offset=off,
              taxonKey=taxon, **BASE)["results"]
    return [dict(key=x["key"], lat=x["decimalLatitude"], lon=x["decimalLongitude"], unc=x.get("coordinateUncertaintyInMeters"),
                 basis=x.get("basisOfRecord"), year=x.get("year"), dataset=x.get("datasetKey"), species=x.get("speciesKey"),
                 family=x.get("familyKey"), genus=x.get("genusKey"), elev=x.get("elevation"),
                 elev_acc=x.get("elevationAccuracy")) for x in res if keep(x)]


CACHE = Path("fog_cache")
T0 = time.time()
BUDGET_S = 75 * 60


def cached(name, fn):
    f = CACHE / f"{name}.json"
    if f.exists():
        return json.loads(f.read_text())
    if time.time() - T0 > BUDGET_S:
        print("time budget reached; rerun resumes from the cache", flush=True)
        raise SystemExit(75)
    v = fn()
    CACHE.mkdir(exist_ok=True)
    f.write_text(json.dumps(v))
    return v


def fetch_taxon(taxon, pages_total=None):
    rng = np.random.default_rng(taxon)                      # fixed per taxon, so a resumed job draws the same pages
    parts = [(tuple(b), n) for b, n in cached(f"parts_{taxon}", lambda: partitions(taxon))]
    total = sum(n for _, n in parts)
    jobs = [(box, int(o)) for box, n in parts for o in range(0, min(n, 99900), 300)]
    print("taxon", taxon, "partitions", len(parts), "largest", max(n for _, n in parts), "pages available", len(jobs),
          f"{time.time() - T0:.0f}s", flush=True)
    if pages_total is not None and len(jobs) > pages_total:      # uniform over all pages, so proportional to record density
        jobs = [jobs[i] for i in np.sort(rng.choice(len(jobs), pages_total, replace=False))]
    rows = []
    for i, (box, off) in enumerate(jobs):
        rows += cached(f"pe_{taxon}_{'_'.join(map(str, box))}_{off}", lambda: page(taxon, box, off))
        if i % 20 == 0:
            print("page", i, "/", len(jobs), f"{time.time() - T0:.0f}s", flush=True)
    d = pd.DataFrame(rows).drop_duplicates("key")
    print("taxon", taxon, "partitions", len(parts), "records in GBIF", total, "pages", len(jobs), "kept", len(d), flush=True)
    return d, dict(partitions=len(parts), gbif=int(total), pages=len(jobs), kept=int(len(d)))


def coord_quality(v):
    """Share of records whose coordinates look rounded: 2 decimals, or the centre of a 1 km / 10 km JIS mesh."""
    la, lo = v.lat.to_numpy(float), v.lon.to_numpy(float)

    def centre(nla, nlo, tol=0.02):
        a, b = np.mod(la * nla, 1), np.mod(lo * nlo, 1)
        return float(((np.abs(a - .5) < tol) & (np.abs(b - .5) < tol)).mean())
    return dict(records=int(len(v)), unique_coords=int(len(v.drop_duplicates(["lat", "lon"]))),
                unc_stated=float(v.unc.notna().mean()), elev_stated=float(v.elev.notna().mean()),
                two_decimals=float(((np.abs(la * 100 - np.round(la * 100)) < 1e-6) & (np.abs(lo * 100 - np.round(lo * 100)) < 1e-6)).mean()),
                mesh1km_centre=centre(120, 80), mesh10km_centre=centre(12, 8))


def stage_fetch():
    out = Path("fog_rec")
    out.mkdir(exist_ok=True)
    meta = {}
    h, meta["hymeno"] = fetch_taxon(HYMENO)
    f, meta["ferns_sample"] = fetch_taxon(POLYPOD, pages_total=200)
    u, meta["usnea"] = fetch_taxon(USNEA)
    p, meta["parmel"] = fetch_taxon(PARMEL)
    f, p = f[f.family != HYMENO], p[p.genus != USNEA]
    parts = [h.assign(pair="fern", g=1), f.assign(pair="fern", g=0), u.assign(pair="lichen", g=1), p.assign(pair="lichen", g=0)]
    d = pd.concat(parts, ignore_index=True)
    d = d[~(d.unc > 5000)]
    d["c2"] = d.lat.round(2).astype(str) + "_" + d.lon.round(2).astype(str)
    raw = d.groupby(["pair", "g"]).size().to_dict()
    d["first"] = ~d.duplicated(["pair", "g", "c2"])
    meta["records_after_filters"] = {f"{k[0]}_{k[1]}": int(v) for k, v in raw.items()}
    meta["cells"] = {f"{k[0]}_{k[1]}": int(v) for k, v in d[d["first"]].groupby(["pair", "g"]).size().items()}
    meta["basis"] = {f"{k[0]}_{k[1]}": v.basis.value_counts().to_dict() for k, v in d.groupby(["pair", "g"])}
    meta["coords"] = {f"{k[0]}_{k[1]}": coord_quality(v) for k, v in d.groupby(["pair", "g"])}
    d = d[d["first"] | ~d.duplicated(["pair", "g", "lat", "lon", "elev"])].reset_index(drop=True)
    d["uid"] = np.arange(len(d))
    st = []
    for k, name in STEW.items():
        x, _ = fetch_taxon(k)
        st.append(x.assign(species_name=name))
    pd.concat(st).to_csv(out / "stewartia_elev.csv", index=False)
    print(json.dumps(meta, indent=1), flush=True)
    d.to_csv(out / "records.csv", index=False)
    (out / "fetch_meta.json").write_text(json.dumps(meta, indent=1))


def records():
    return pd.read_csv(glob.glob("fog_rec/**/records.csv", recursive=True)[0])


# ------------------------------------------------------------------ s2
def stage_s2(chunk, nchunks, out: Path):
    import rasterio as rio
    from affine import Affine
    from pyproj import Transformer
    from scipy import ndimage
    import stewartia_validation as sv
    out.mkdir(parents=True, exist_ok=True)
    d = records()
    names = subprocess.run(["gh", "api", "--paginate", f"repos/{os.environ['GH_REPO']}/actions/runs/{SRC_RUN}/artifacts",
                            "-q", ".artifacts[].name"], capture_output=True, text=True, check=True).stdout.split()
    tiles = sorted(n.replace("jp-cog-", "") for n in names if n.startswith("jp-cog-"))[chunk::nchunks]
    print("tiles", len(tiles), flush=True)
    rows = []
    for tile in tiles:
        dl = Path("cog") / tile
        r = subprocess.run(["gh", "run", "download", SRC_RUN, "-n", f"jp-cog-{tile}", "-D", str(dl)], capture_output=True, text=True)
        f = glob.glob(str(dl / "*_s2cloud_20m.tif"))
        if r.returncode or not f:
            print("COG_MISSING", tile, r.stderr[:120], flush=True)
            continue
        with rio.open(f[0]) as s:
            nm, crs, tr = list(s.descriptions), s.crs, s.transform

            def rd(key):
                a = s.read(sv.band_index(nm, key)).astype(np.float32)
                a[a == 65535] = np.nan
                return a
            nv60 = sv.agg3(np.nan_to_num(rd("n_valid"), nan=0), "sum")
            snow60 = sv.agg3(rd("snow_annual") / 1e4)
            fld = {k: sv.agg3(rd(v) / 1e4) for k, v in sv.SEASONS.items()}
        shutil.rmtree(dl, ignore_errors=True)
        t60 = Affine(tr.a * 3, tr.b, tr.c, tr.d, tr.e * 3, tr.f)
        H, W = nv60.shape
        good = (nv60 >= 150) & (np.nan_to_num(snow60, nan=1.0) < .05)
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(d.lon.values, d.lat.values)
        col, row = (x - t60.c) / t60.a, (y - t60.f) / t60.e
        edge = np.minimum.reduce([col, row, W - col, H - row]) * abs(t60.a)
        ins = np.flatnonzero(edge >= 1500)
        if not len(ins):
            print("tile", tile, "records 0", flush=True)
            continue
        z = sv.dem_on_grid(crs, t60, (H, W))
        ok = np.isfinite(z)
        k = 17                                              # ~1 km square window on the 60 m grid
        zm = ndimage.uniform_filter(np.where(ok, z, 0), k, mode="constant") / np.maximum(ndimage.uniform_filter(ok.astype(np.float32), k, mode="constant"), 1e-6)
        vg = np.where(good, fld["jja"], np.nan)
        vo = np.isfinite(vg)
        share = ndimage.uniform_filter(vo.astype(np.float32), k, mode="constant")
        v1k = np.where(share > .3, ndimage.uniform_filter(np.where(vo, vg, 0).astype(np.float32), k, mode="constant") / np.maximum(share, 1e-6), np.nan)
        ci, ri = np.floor(col[ins]).astype(int), np.floor(row[ins]).astype(int)
        part = pd.DataFrame(dict(uid=d.uid.values[ins], tile=tile, edge_m=edge[ins],
                                 v60_jja=np.where(good[ri, ci], fld["jja"][ri, ci], np.nan),
                                 v60_djf=np.where(good[ri, ci], fld["djf"][ri, ci], np.nan),
                                 v1k_jja=v1k[ri, ci], z60=z[ri, ci], tpi=z[ri, ci] - zm[ri, ci]))
        rows.append(part)
        print("tile", tile, "records", len(part), flush=True)
    pd.concat(rows).to_csv(out / f"s2_{chunk}.csv", index=False) if rows else pd.DataFrame(columns=["uid"]).to_csv(out / f"s2_{chunk}.csv", index=False)


# ------------------------------------------------------------------ clim
def stage_clim():
    import rasterio as rio
    import stewartia_climate as sc
    out = Path("fog_clim")
    out.mkdir(exist_ok=True)
    d = records()
    lon, lat = d.lon.to_numpy(float), d.lat.to_numpy(float)
    res = pd.DataFrame(dict(uid=d.uid))
    files = {f["name"]: f for f in requests.get("https://api.figshare.com/v2/articles/1531955/files?page_size=100", timeout=60).json()}
    tmp = Path("ee_tmp.tif")
    for season, months in (("jja", (6, 7, 8)), ("djf", (12, 1, 2))):
        vals = []
        for m in months:
            f = files[f"MCD09_mean_{m:02d}.tif"]
            for k in range(3):
                try:
                    with requests.get(f["download_url"], stream=True, timeout=(30, 600)) as r:
                        r.raise_for_status()
                        with open(tmp, "wb") as fh:
                            for chunk in r.iter_content(2 ** 22):
                                fh.write(chunk)
                    with rio.open(tmp) as src:
                        v = np.array([x[0] for x in src.sample(list(zip(lon, lat)))], float)
                        v[v == src.nodata] = np.nan
                    vals.append(v / 10000.0)
                    break
                except Exception as e:  # noqa: BLE001
                    print("EARTHENV_FAIL", m, str(e)[:120], flush=True)
                    if k == 2:
                        raise
                finally:
                    tmp.unlink(missing_ok=True)
        res[f"ee_{season}"] = np.nanmean(np.vstack(vals), axis=0)
    for var in ("tas", "pr"):
        for season, months in (("jja", (6, 7, 8)), ("djf", (12, 1, 2))):
            vals = []
            for m in months:
                v, med, so = sc.fetch_sample(f"{var}/CHELSA_{var}_{m:02d}_1981-2010_V.2.1.tif", lon, lat)
                vals.append(sc.to_units(var, v, med, so))
            a = np.vstack(vals)
            res[f"{var}_{season}"] = a.mean(0) if var == "tas" else a.sum(0)
    hv = []
    for m in (6, 7, 8):
        v, med, so = sc.fetch_sample(f"hurs/CHELSA_hurs_{m:02d}_1981-2010_V.2.1.tif", lon, lat)
        hv.append(sc.to_units("hurs", v, med, so))
    res["hurs"] = np.mean(hv, 0)
    print("CLIM medians", res.drop(columns="uid").median().to_dict(), flush=True)
    res.to_csv(out / "clim.csv", index=False)


# ------------------------------------------------------------------ statistics (two groups: g=1 target, g=0 control)
def block_weights(nb, n=NBOOT):
    idx = RNG.integers(0, nb, (n, nb))
    W = np.zeros((n, nb))
    np.add.at(W, (np.repeat(np.arange(n), nb), idx.ravel()), 1)
    return W


def q(b):
    b = np.asarray(b, float)
    b = b[np.isfinite(b)]
    if len(b) < 100:
        return np.nan, np.nan, np.nan
    return float(np.quantile(b, .025)), float(np.quantile(b, .975)), float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))


def diff_means(t, var):
    t = t.dropna(subset=[var])
    ub, bi = np.unique(t.block, return_inverse=True)
    nb = len(ub)
    g = t.g.to_numpy() == 1
    v = t[var].to_numpy(float)
    S1, C1 = np.bincount(bi, v * g, nb), np.bincount(bi, g.astype(float), nb)
    S0, C0 = np.bincount(bi, v * ~g, nb), np.bincount(bi, (~g).astype(float), nb)
    W = block_weights(nb)
    bs = (W @ S1) / (W @ C1) - (W @ S0) / (W @ C0)
    lo, hi, p = q(bs)
    return dict(est=float(v[g].mean() - v[~g].mean()), lo=lo, hi=hi, p=p, n1=int(g.sum()), n0=int((~g).sum()))


def strat(t, var):
    rows = []
    for (blk, _), s in t.dropna(subset=[var]).groupby(["block", "band"]):
        a, b = s[s.g == 1][var], s[s.g == 0][var]
        if len(a) and len(b):
            rows.append((blk, a.mean() - b.mean(), min(len(a), len(b))))
    if len(rows) < 3:
        return dict(strata=len(rows), est=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    r = pd.DataFrame(rows, columns=["block", "diff", "w"])
    ub, bi = np.unique(r.block, return_inverse=True)
    Ws = block_weights(len(ub))[:, bi] * r.w.to_numpy()[None, :]
    lo, hi, p = q((Ws @ r["diff"].to_numpy()) / Ws.sum(1))
    return dict(strata=len(r), blocks=len(ub), est=float(np.average(r["diff"], weights=r.w)), lo=lo, hi=hi, p=p)


def partial(t, var, covs):
    import stewartia_elevation as se
    s = t.dropna(subset=[var, "z60"] + covs)
    s = s[s.groupby("block")[var].transform("size") >= 2]
    zk = s.z60 / 1000.0
    cols = [s.g.astype(float), zk, zk ** 2] + [(s[c] - s[c].mean()) / s[c].std() for c in covs]
    M = pd.DataFrame(np.column_stack(cols + [s[var].astype(float)]), index=s.index)
    M = M - M.groupby(s.block.to_numpy()).transform("mean")
    Z = M.to_numpy()
    beta, bb, nb = se.boot_ols(Z[:, :-1], Z[:, -1], s.block.to_numpy())
    lo, hi, p = q(bb[:, 0])
    return dict(est=float(beta[0]), lo=lo, hi=hi, p=p, n=int(len(s)), blocks=int(nb))


def added(t, base, extra):
    import stewartia_climate as sc
    feats = base + extra
    s = t.dropna(subset=[c for c in feats if c != "z2"] + ["z60"]).copy()
    s["z2"] = (s.z60 / 1000.0) ** 2
    y, g = s.g.to_numpy(float), s.block.to_numpy()
    L0, L1 = sc.cv_loss(s[base].to_numpy(float), y, g), sc.cv_loss(s[feats].to_numpy(float), y, g)
    dl = L1 - L0
    ub, bi = np.unique(g, return_inverse=True)
    W = block_weights(len(ub))
    lo, hi, p = q((W @ np.bincount(bi, dl, len(ub))) / (W @ np.bincount(bi, minlength=len(ub))))
    null = float(-(y * np.log(y.mean()) + (1 - y) * np.log(1 - y.mean())).mean())
    return dict(est=float(dl.mean()), lo=lo, hi=hi, p=p, L0=float(L0.mean()), L1=float(L1.mean()), null=null, n=int(len(s)))


def holm(ps):
    ps = np.asarray(ps, float)
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def fmt(r, nd=3):
    if not np.isfinite(r.get("est", np.nan)):
        return "–"
    return f"{r['est']:+.{nd}f}（{r['lo']:+.{nd}f}〜{r['hi']:+.{nd}f}）"


def analyse(d, md, rep, level="##"):
    """T1-T4 for both pairs on the given records; appends tables to md, numbers to rep, returns the verdicts."""
    base = ["z60", "z2"] + CLIM
    T3p, keys = [], []
    for p, plab in PAIRS.items():
        t = d[d.pair == p]
        n1, n0 = int((t.g == 1).sum()), int((t.g == 0).sum())
        md += [f"{level} {plab}（{n1}・{n0}区画）", ""]
        rep[p] = dict(n1=n1, n0=n0)
        if min(n1, n0) < 30:
            md += ["記録が少なく計算しない。", ""]
            continue
        md += ["|変数|対象の平均|対照の平均|T1 全体|T2 区画×100 m帯|T3 気候をそろえる|T3＋湿度|T4 見分ける力（負＝良くなる）|",
               "|---|---|---|---|---|---|---|---|"]
        for v, vl in CLOUD.items():
            r1, r2, r3, r3h = diff_means(t, v), strat(t, v), partial(t, v, CLIM), partial(t, v, CLIM + ["hurs"])
            r4 = added(t, base, [v]) if v != "v60_djf" else dict(est=np.nan)
            rep[p][v] = dict(T1=r1, T2=r2, T3=r3, T3_hurs=r3h, T4=r4)
            if v in PRIMARY:
                T3p.append(r3["p"])
                keys.append((p, v))
            m1, m0 = t[t.g == 1][v].mean(), t[t.g == 0][v].mean()
            md.append(f"|{vl}|{m1:.3f}|{m0:.3f}|{fmt(r1)}|{fmt(r2)}|{fmt(r3)}|{fmt(r3h)}|{fmt(r4, 4)}|")
        r4 = rep[p]["v60_jja"]["T4"]
        md += ["", f"参考：見分ける損失は、予測なし {r4['null']:.3f} → 気候だけ {r4['L0']:.3f} → 気候＋S2夏 {r4['L1']:.3f}", "",
               "|地形・気候|対象の平均|対照の平均|T2 区画×100 m帯|", "|---|---|---|---|"]
        for v, vl in (("tpi", "地形位置（m、負＝谷）"), ("z60", "標高（m）"), ("tas_jja", "夏の気温（℃）"), ("pr_jja", "夏の降水（mm）"),
                      ("hurs", "夏の湿度（%）")):
            r2 = strat(t, v) if v != "z60" else dict(est=np.nan)
            rep[p][v] = dict(mean1=float(t[t.g == 1][v].mean()), mean0=float(t[t.g == 0][v].mean()), T2=r2)
            md.append(f"|{vl}|{t[t.g == 1][v].mean():.2f}|{t[t.g == 0][v].mean():.2f}|{fmt(r2, 2)}|")
        md.append("")
    verdict = {}
    md += [f"{level} 判定", "", "|対象|変数|T3 Holm補正p|T3 ＞0|T4 ＜0|拾える|", "|---|---|---:|---|---|---|"]
    for (p, v), a in zip(keys, holm(T3p) if T3p else []):
        r3, r4 = rep[p][v]["T3"], rep[p][v]["T4"]
        c3 = bool(np.isfinite(r3["lo"]) and r3["lo"] > 0 and a < .05)
        c4 = bool(np.isfinite(r4["hi"]) and r4["hi"] < 0)
        verdict[f"{p}:{v}"] = dict(holm=float(a), T3=c3, T4=c4, detects=c3 and c4)
        md.append(f"|{PAIRS[p]}|{CLOUD[v]}|{a:.3f}|{'○' if c3 else '×'}|{'○' if c4 else '×'}|{'○' if c3 and c4 else '×'}|")
    md.append("")
    rep["verdict"] = verdict
    return verdict


def label_check(lab, dem):
    """Specimen-label elevation against terrain elevation at the recorded coordinates."""
    ok = np.isfinite(lab) & np.isfinite(dem)
    e = np.abs(lab[ok] - dem[ok])
    if len(e) == 0:
        return dict(n=0)
    return dict(n=int(len(e)), label_mean=float(lab[ok].mean()), dem_mean=float(dem[ok].mean()), median_abs=float(np.median(e)),
                within100=float((e <= 100).mean()), over300=float((e > 300).mean()))


def stage_stats():
    import stewartia_species as ss
    out = Path("res")
    out.mkdir(exist_ok=True)
    d = records()
    s2 = pd.concat([pd.read_csv(f) for f in glob.glob("fog_s2/**/s2_*.csv", recursive=True)])
    s2 = s2.sort_values("edge_m").drop_duplicates("uid", keep="last").drop(columns=["tile", "edge_m"])
    d = d.merge(s2, on="uid", how="inner").merge(pd.read_csv(glob.glob("fog_clim/**/clim.csv", recursive=True)[0]), on="uid", how="left")
    d = d[np.isfinite(d.z60) & np.isfinite(d.v60_jja)].copy()
    d = ss.mci(d)
    d = d.dropna(subset=["v60_jja", "mci_annual", "ee_jja"] + CLIM + ["hurs"]).reset_index(drop=True)
    d["block"] = ss.blocks(d)
    d["band"] = np.floor(d.z60 / 100).astype(int)
    meta = json.loads(Path(glob.glob("fog_rec/**/fetch_meta.json", recursive=True)[0]).read_text())
    rep = dict(fetch=meta, main={}, consistent={}, label={})
    md = ["# 陽性対照：雲の層は霧・湿り気に頼る生物を拾えるか", "",
          "手順：docs/FOG_TAXA_PLAN.md。差は対象−対照、正＝対象の方が雲が多い。区間は50 km区画のブートストラップ95%。", "",
          "# 1. 事前に決めた解析", ""]
    v = analyse(d[d["first"]], md, rep["main"])
    kiri = any(x["detects"] for k, x in v.items() if not k.endswith("ee_jja"))
    modis = any(x["detects"] for k, x in v.items() if k.endswith("ee_jja"))
    rep["conclusion"] = "kiriの変数で拾える" if kiri else "MODISだけで拾える" if modis else "どれも拾えない"
    md += [f"事前の規則による判定：**{rep['conclusion']}**", "", "# 2. 座標の診断（結果を見た後の追加）", "",
           "|群|記録|座標の種類|精度の記載|標高の記載|小数2桁|1 kmメッシュ中心|10 kmメッシュ中心|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    names = {"fern_1": "コケシノブ科", "fern_0": "ほかのシダ", "lichen_1": "サルオガセ属", "lichen_0": "ほかのウメノキゴケ科"}
    for k, nm in names.items():
        c = meta["coords"][k]
        md.append(f"|{nm}|{c['records']}|{c['unique_coords']}|" + "|".join(
            f"{100 * c[x]:.0f}%" for x in ("unc_stated", "elev_stated", "two_decimals", "mesh1km_centre", "mesh10km_centre")) + "|")
    md += ["", "ラベルの標高と、座標の地点のDEM標高の比較（異なる座標×標高ごと）：", "",
           "|群|n|ラベルの平均|DEMの平均|差の絶対値の中央値|100 m以内|300 m超|", "|---|---:|---:|---:|---:|---:|---:|"]
    stew = pd.read_csv(glob.glob("fog_rec/**/stewartia_elev.csv", recursive=True)[0])
    sr = ss.records().merge(stew[["key", "elev"]], on="key", how="left")
    groups = [(nm, d[(d.pair == k[:-2]) & (d.g == int(k[-1]))]) for k, nm in names.items()]
    groups += [(ss.SP[k], sr[sr.species == k]) for k in ss.SP]
    for nm, t in groups:
        c = label_check(t.elev.to_numpy(float), t.z60.to_numpy(float))
        rep["label"][nm] = c
        md.append(f"|{nm}|{c['n']}|{c['label_mean']:.0f} m|{c['dem_mean']:.0f} m|{c['median_abs']:.0f} m|{100 * c['within100']:.0f}%|{100 * c['over300']:.0f}%|"
                  if c["n"] else f"|{nm}|0|–|–|–|–|–|")
    good = d[(np.abs(d.elev - d.z60) <= 100) & ~(d.elev_acc > 100)].drop_duplicates(["pair", "g", "c2"])
    md += ["", "# 3. ラベルの標高と100 m以内で合う記録だけの再検定（事後・参考）", ""]
    analyse(good, md, rep["consistent"])
    (out / "README.md").write_text("\n".join(md) + "\n")
    json.dump(rep, open(out / "fog_taxa.json", "w"), ensure_ascii=False, indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o))
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["probe", "fetch", "s2", "clim", "stats"])
    ap.add_argument("--chunk", default="0/1")
    a = ap.parse_args()
    if a.stage == "s2":
        i, n = (int(x) for x in a.chunk.split("/"))
        stage_s2(i, n, Path("fog_s2_out"))
    else:
        {"probe": probe, "fetch": stage_fetch, "clim": stage_clim, "stats": stage_stats}[a.stage]()
