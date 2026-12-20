"""Scene-by-scene ground validation of the Sentinel-2 SCL cloud frequency (protocol: docs/S2_GROUND_VALIDATION_PLAN.md).

  stations            - Japanese NOAA ISD stations in the analysis regions (coordinates: artifact only)
  match --chunk i/n   - per station: STAC scenes, SCL window at the station, nearest ISD report (±30 min)
  score               - per-scene and per-station metrics (no coordinates)
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

STAC = "https://earth-search.aws.element84.com/v1/search"
COLL = "sentinel-2-c1-l2a"
PERIOD = "2018-01-01T00:00:00Z/2025-12-31T23:59:59Z"
ISD_HISTORY = ["https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv",
               "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"]
GH = "https://noaa-global-hourly-pds.s3.amazonaws.com/{y}/{sid}.csv"
JAPAN = {"kyushu": [129.55, 30.9, 132.1, 34.0], "yakushima_tanega": [130.3, 30.2, 131.1, 30.9],
         "tsushima": [129.15, 34.05, 129.5, 34.75], "shikoku_chugoku": [130.8, 32.7, 134.8, 35.7],
         "kinki_kii": [134.2, 33.4, 136.9, 35.8], "chubu_kanto": [136.5, 34.5, 140.9, 37.0],
         "izu": [138.7, 32.4, 140.0, 35.0], "tohoku": [139.4, 37.0, 142.1, 41.6], "sado": [138.15, 37.75, 138.6, 38.35],
         "hokkaido": [139.3, 41.3, 145.9, 45.6], "ryukyu": [126.9, 26.0, 130.1, 28.6]}
RADIUS_PX = 50                     # 1 km at 20 m
CLOUDY = 7                         # ISD coverage code: 07 = BKN / 7 oktas, 08 = OVC, 09 = obscured


def http(method, url, **kw):
    for k in range(5):
        try:
            r = requests.request(method, url, timeout=(15, 120), **kw)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except Exception:  # noqa: BLE001
            if k == 4:
                return None
            time.sleep(3 * (k + 1))


# ------------------------------------------------------------------ stations
def cmd_stations(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for u in ISD_HISTORY:
        r = http("GET", u)
        if r is not None:
            break
    h = pd.read_csv(io.StringIO(r.text), dtype=str)
    for c, k in (("LAT", "lat"), ("LON", "lon"), ("ELEV(M)", "elev")):
        h[k] = pd.to_numeric(h[c], errors="coerce")
    h = h[h.CTRY.eq("JA") & (h.BEGIN <= "20180101") & (h.END >= "20250101")]
    inside = np.zeros(len(h), bool)
    for w, s, e, n in JAPAN.values():
        inside |= h.lon.between(w, e).to_numpy() & h.lat.between(s, n).to_numpy()
    h = h[inside].assign(sid=lambda d: d.USAF + d.WBAN, name=lambda d: d["STATION NAME"])
    h = h.drop_duplicates("sid")[["sid", "name", "ICAO", "lat", "lon", "elev"]].reset_index(drop=True)
    h.to_csv(out / "stations.csv", index=False)
    print("stations", len(h), "with ICAO", int(h.ICAO.notna().sum()), flush=True)


# ------------------------------------------------------------------ satellite
def scenes_at(lon: float, lat: float) -> pd.DataFrame:
    body = dict(collections=[COLL], intersects=dict(type="Point", coordinates=[lon, lat]), datetime=PERIOD, limit=200)
    rows, url = [], STAC
    while True:
        r = http("POST", url, json=body)
        if r is None:
            break
        page = r.json()
        for it in page.get("features", []):
            a = it.get("assets", {}).get("scl")
            if a:
                p = it["properties"]
                rows.append(dict(id=it["id"], datetime=p["datetime"], scl=a["href"],
                                 baseline=p.get("s2:processing_baseline"), updated=p.get("updated")))
        nxt = [l for l in page.get("links", []) if l.get("rel") == "next"]
        if not nxt:
            break
        url, body = nxt[0]["href"], nxt[0].get("body", body)
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d["t"] = pd.to_datetime(d.datetime, utc=True, format="ISO8601")
    d["key"] = d.t.dt.strftime("%Y%m%d%H%M")
    return d.sort_values(["key", "baseline", "updated"]).drop_duplicates("key", keep="last").reset_index(drop=True)


def scl_window(href: str, lon: float, lat: float) -> dict | None:
    import rasterio as rio
    from rasterio.warp import transform
    from rasterio.windows import Window
    for k in range(3):
        try:
            with rio.open(href) as f:
                (x,), (y,) = transform("EPSG:4326", f.crs, [lon], [lat])
                row, col = f.index(x, y)
                win = Window(col - RADIUS_PX, row - RADIUS_PX, 2 * RADIUS_PX + 1, 2 * RADIUS_PX + 1)
                a = f.read(1, window=win, boundless=True, fill_value=0)
            break
        except Exception:  # noqa: BLE001
            if k == 2:
                return None
            time.sleep(2 * (k + 1))
    c = RADIUS_PX
    centre = int(a[c, c])
    yy, xx = np.ogrid[-c:c + 1, -c:c + 1]
    disk = (yy ** 2 + xx ** 2) <= c * c
    v = disk & (a >= 2) & (a <= 11)
    m3 = a[c - 1:c + 2, c - 1:c + 2]
    v3 = (m3 >= 2) & (m3 <= 11)
    return dict(scl_class=centre, px_valid=int(2 <= centre <= 11), px_cloud=int(centre in (8, 9)),
                px_cirrus=int(centre == 10), m3_valid=int(v3.sum()), m3_cloud=int(np.isin(m3, (8, 9)).sum()),
                km_valid=int(v.sum()), km_cloud_frac=float(np.isin(a[v], (8, 9)).mean()) if v.any() else np.nan,
                km_cirrus_frac=float((a[v] == 10).mean()) if v.any() else np.nan)


# ------------------------------------------------------------------ ground
def _cov(s) -> float:
    try:
        v = int(str(s)[:2])
    except ValueError:
        return np.nan
    return float(v) if v <= 10 else np.nan


def _layers(row) -> tuple[float, float]:
    """Max coverage over GA layers, and over layers with base ≤ 3000 m."""
    tot, low = np.nan, np.nan
    for k in range(1, 7):
        s = row.get(f"GA{k}")
        if not isinstance(s, str) or not s:
            continue
        p = s.split(",")
        cov = _cov(p[0])
        if np.isnan(cov):
            continue
        tot = cov if np.isnan(tot) else max(tot, cov)
        try:
            base = float(p[2])
        except (IndexError, ValueError):
            base = np.nan
        if cov == 9 or (np.isfinite(base) and base <= 3000 and abs(base) < 99999):
            low = cov if np.isnan(low) else max(low, cov)
    if np.isfinite(tot) and np.isnan(low):
        low = 0.0                          # layers reported, none at or below 3000 m
    return tot, low


def ground_year(sid: str, y: int) -> pd.DataFrame:
    r = http("GET", GH.format(y=y, sid=sid))
    if r is None:
        return pd.DataFrame()
    a = pd.read_csv(io.StringIO(r.text), dtype=str, low_memory=False)
    a["t"] = pd.to_datetime(a.DATE, utc=True, errors="coerce")
    a = a[a.t.dt.hour.between(0, 3)].copy()            # overpasses are ~01-02 UTC
    out = pd.DataFrame(dict(t=a.t, rtype=a.get("REPORT_TYPE", pd.Series("", index=a.index)).astype(str).str.strip()))
    gf = a["GF1"].map(_cov) if "GF1" in a else pd.Series(np.nan, index=a.index)
    lay = a.apply(_layers, axis=1, result_type="expand") if any(f"GA{k}" in a for k in range(1, 7)) else \
        pd.DataFrame({0: np.nan, 1: np.nan}, index=a.index)
    out["cover_total"] = gf.where(gf.notna(), lay[0])
    out["cover_low"] = lay[1]
    vis = a["VIS"].astype(str) if "VIS" in a else pd.Series("", index=a.index)
    dist = pd.to_numeric(vis.str[:6], errors="coerce")
    ok = dist.notna() & (dist < 999999) & ~vis.str[7:8].isin(list("2367"))
    mw = pd.to_numeric(a["MW1"].astype(str).str[:2], errors="coerce") if "MW1" in a else pd.Series(np.nan, index=a.index)
    aw = pd.to_numeric(a["AW1"].astype(str).str[:2], errors="coerce") if "AW1" in a else pd.Series(np.nan, index=a.index)
    au = a["AU1"].astype(str) if "AU1" in a else pd.Series("", index=a.index)
    fogcode = mw.between(41, 49) | aw.between(30, 35) | au.str.split(",").str[3].eq("2")   # AU1 obscuration 2 = fog
    out["vis"] = dist.where(ok)
    out["fog"] = (ok & (dist < 1000) & fogcode).astype(float).where(ok)

    def temp(s):
        v = pd.to_numeric(s.astype(str).str[:5], errors="coerce")
        return (v / 10).where(v.abs() < 900)
    t, td = temp(a["TMP"]) if "TMP" in a else np.nan, temp(a["DEW"]) if "DEW" in a else np.nan
    out["rh"] = (100 * np.exp(17.625 * td / (243.04 + td) - 17.625 * t / (243.04 + t))).clip(upper=100)
    return out.dropna(subset=["t"])


def match_station(st, scenes: pd.DataFrame) -> pd.DataFrame:
    g = pd.concat([ground_year(st.sid, y) for y in sorted(scenes.t.dt.year.unique())], ignore_index=True)
    if g.empty:
        return pd.DataFrame()
    g = g.dropna(subset=["cover_total", "vis", "rh"], how="all").sort_values("t")
    s = scenes.sort_values("t")
    m = pd.merge_asof(s, g.rename(columns={"t": "tg"}), left_on="t", right_on="tg", direction="nearest",
                      tolerance=pd.Timedelta("30min"))
    m["dt_min"] = (m.tg - m.t).dt.total_seconds() / 60
    return m


def cmd_match(out: Path, stations: Path, chunk: str) -> None:
    i, n = (int(x) for x in chunk.split("/"))
    st = pd.read_csv(stations, dtype={"sid": str}).iloc[i::n]
    out.mkdir(parents=True, exist_ok=True)
    allrows = []
    for s in st.itertuples():
        sc = scenes_at(s.lon, s.lat)
        if sc.empty:
            print("NOSCENE", s.sid, flush=True)
            continue
        with ThreadPoolExecutor(12) as ex:
            win = list(ex.map(lambda h: scl_window(h, s.lon, s.lat), sc.scl))
        ok = [w is not None for w in win]
        sc = sc[ok].reset_index(drop=True)
        sc = pd.concat([sc, pd.DataFrame([w for w in win if w is not None])], axis=1)
        m = match_station(s, sc)
        if m.empty:
            print("NOGROUND", s.sid, len(sc), flush=True)
            continue
        m = m.drop(columns=["scl", "baseline", "updated", "id", "key", "datetime"], errors="ignore")
        m.insert(0, "sid", s.sid)
        allrows.append(m)
        print("STATION", s.sid, s.name, len(sc), "matched", int(m.tg.notna().sum()),
              "read_fail", ok.count(False), flush=True)
    if allrows:
        pd.concat(allrows).to_csv(out / f"matches_{i:02d}.csv.gz", index=False)


# ------------------------------------------------------------------ score
def kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def categorical(sat: np.ndarray, gnd: np.ndarray) -> dict:
    sat, gnd = sat.astype(bool), gnd.astype(bool)
    hit, miss = (sat & gnd).sum(), (~sat & gnd).sum()
    fa, cn = (sat & ~gnd).sum(), (~sat & ~gnd).sum()
    return dict(n=int(len(sat)), ground_rate=float(gnd.mean()), sat_rate=float(sat.mean()),
                pod=float(hit / max(hit + miss, 1)), far=float(fa / max(hit + fa, 1)),
                accuracy=float((hit + cn) / max(len(sat), 1)), kappa=kappa(sat, gnd))


def cmd_score(inp: Path, stations: Path, out: Path) -> None:
    from scipy.stats import spearmanr
    out.mkdir(parents=True, exist_ok=True)
    st = pd.read_csv(stations, dtype={"sid": str})
    d = pd.concat([pd.read_csv(f, dtype={"sid": str}) for f in sorted(inp.rglob("matches_*.csv.gz"))])
    d["t"] = pd.to_datetime(d.t, utc=True, format="ISO8601")
    d = d.merge(st[["sid", "name", "elev"]], on="sid", how="left")
    base = d[(d.px_valid == 1) & d.tg.notna()].copy()
    lines = ["# Sentinel-2 cloud frequency (20 m): ground validation", "",
             "Protocol: docs/S2_GROUND_VALIDATION_PLAN.md (fixed before running). Cloud = SCL 8/9 at the station pixel; "
             "ground cloudy = ISD coverage code ≥ 07 (BKN, OVC) or 09 (obscured) in the nearest report within ±30 min.", "",
             f"Stations with scenes {d.sid.nunique()}; scene–report pairs with a valid pixel {len(base)} at {base.sid.nunique()} stations; "
             f"median |Δt| {base.dt_min.abs().median():.0f} min.", ""]
    res = {}
    # 1. per-scene, total cover
    c = base.dropna(subset=["cover_total"])
    res["scene_total"] = categorical(c.px_cloud.to_numpy(), (c.cover_total >= CLOUDY).to_numpy())
    c3 = c[c.m3_valid >= 5]
    res["scene_total_3x3"] = categorical((c3.m3_cloud >= 5).to_numpy(), (c3.cover_total >= CLOUDY).to_numpy())
    rho_km = spearmanr(c.km_cloud_frac, c.cover_total, nan_policy="omit")[0]
    cl = base.dropna(subset=["cover_low"])
    res["scene_low_cloud"] = categorical(cl.px_cloud.to_numpy(), (cl.cover_low >= CLOUDY).to_numpy())
    lines += ["## Per scene", "", "|Target|n|Ground cloudy %|Satellite cloud %|Hit rate|False alarm|Accuracy|κ|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, lab in (("scene_total", "total cover, pixel"), ("scene_total_3x3", "total cover, 3×3 majority"),
                   ("scene_low_cloud", "cloud base ≤ 3000 m, pixel")):
        r = res[k]
        lines.append(f"|{lab}|{r['n']}|{100*r['ground_rate']:.1f}|{100*r['sat_rate']:.1f}|{r['pod']:.2f}|{r['far']:.2f}|"
                     f"{r['accuracy']:.2f}|{r['kappa']:.2f}|")
    lines += ["", f"Spearman between 1 km cloud fraction and total cover code: {rho_km:.2f}.", ""]
    # seasons
    c = c.assign(season=c.t.dt.month.map({12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
                                          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}))
    lines += ["|Season|n|Ground cloudy %|Satellite cloud %|Hit rate|False alarm|κ|", "|---|---:|---:|---:|---:|---:|---:|"]
    for sname, g in c.groupby("season"):
        r = categorical(g.px_cloud.to_numpy(), (g.cover_total >= CLOUDY).to_numpy())
        res[f"season_{sname}"] = r
        lines.append(f"|{sname}|{r['n']}|{100*r['ground_rate']:.1f}|{100*r['sat_rate']:.1f}|{r['pod']:.2f}|{r['far']:.2f}|{r['kappa']:.2f}|")
    # 2. per-station frequencies on identical scenes
    ps = c.groupby("sid").agg(n=("px_cloud", "size"), sat=("px_cloud", "mean"),
                              gnd=("cover_total", lambda x: float((x >= CLOUDY).mean())))
    ps = ps[ps.n >= 50].join(st.set_index("sid")[["name", "elev"]])
    ps["diff_pp"] = 100 * (ps.sat - ps.gnd)
    rho = spearmanr(ps.sat, ps.gnd)[0] if len(ps) > 3 else np.nan
    res["station"] = dict(stations=int(len(ps)), mae_pp=float(ps.diff_pp.abs().mean()), bias_pp=float(ps.diff_pp.mean()),
                          spearman=float(rho), sat_mean=float(ps.sat.mean()), gnd_mean=float(ps.gnd.mean()))
    lines += ["", "## Per station (≥ 50 matched scenes, same scenes for both)", "",
              f"Stations {len(ps)}; mean absolute difference {ps.diff_pp.abs().mean():.1f} pp; mean bias {ps.diff_pp.mean():+.1f} pp "
              f"(satellite − ground); Spearman across stations {rho:.2f}; satellite mean {100*ps.sat.mean():.1f} %, ground mean "
              f"{100*ps.gnd.mean():.1f} %.", ""]
    ps.round(4).to_csv(out / "per_station.csv")
    # 4. mountain stations: fog / RH98
    mt = base[base.elev >= 250]
    rows = []
    for lab, col in (("fog (vis < 1 km, fog code)", mt.fog >= 1), ("RH ≥ 98 %", mt.rh >= 98)):
        valid = mt.fog.notna() if lab.startswith("fog") else mt.rh.notna()
        if valid.sum() >= 20:
            r = categorical(mt.px_cloud[valid].to_numpy(), col[valid].to_numpy())
            res[f"mountain_{lab[:3]}"] = r
            rows.append(f"|{lab}|{r['n']}|{100*r['ground_rate']:.1f}|{100*r['sat_rate']:.1f}|{r['pod']:.2f}|{r['far']:.2f}|{r['kappa']:.2f}|")
    if rows:
        lines += ["## Stations ≥ 250 m: ground fog or saturation vs pixel cloud", "",
                  f"Stations {mt.sid.nunique()}.", "", "|Target|n|Ground %|Satellite cloud %|Hit rate|False alarm|κ|",
                  "|---|---:|---:|---:|---:|---:|---:|", *rows, ""]
    (out / "scores.json").write_text(json.dumps(res, indent=1))
    (out / "README.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["stations", "match", "score"])
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--stations", type=Path, default=Path("out/stations.csv"))
    p.add_argument("--chunk", default="0/1")
    p.add_argument("--inp", type=Path, default=Path("in"))
    a = p.parse_args(argv)
    if a.cmd == "stations":
        cmd_stations(a.out)
    elif a.cmd == "match":
        cmd_match(a.out, a.stations, a.chunk)
    else:
        cmd_score(a.inp, a.stations, a.out)


if __name__ == "__main__":
    main()
