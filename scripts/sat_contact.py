"""Satellite contact ablation at mountain stations (protocol: docs/SAT_CONTACT_ABLATION_PLAN.md).

  stations              - station table (coordinates: artifact only)
  truth                 - hourly ground truth: NOAA ISD (Japan), CWA CODiS (Taiwan)
  extract --month YYYY-MM - Himawari-9 L2 (mask, phase, top height, optical depth) and L1b (B07/B13/B15) at the
                          station pixels, ERA5 cloud base and surface height, solar zenith
  score                 - S0 / S1 / S2 comparison
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

JP = {"47690099999": "NIKKO", "47622099999": "KARUIZAWA", "47640099999": "KAWAGUCHIKO", "47620099999": "SUWA",
      "47818099999": "UNZENDAKE", "47709099999": "MATSUMOTO AP", "47618099999": "MATSUMOTO", "47617099999": "TAKAYAMA",
      "47637099999": "IIDA", "47789099999": "HIROSHIMA AP", "47639099999": "FUJISAN"}
TW = {"467550": "YUSHAN", "467530": "ALISHAN", "467650": "SUN MOON LAKE"}
MONTHS = pd.period_range("2023-08", "2025-12", freq="M")
DAYS, HOURS = (3, 10, 17, 24), (0, 3, 6, 9, 12, 15, 18, 21)
H9 = "https://noaa-himawari9.s3.amazonaws.com"
ISD_HISTORY = ["https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv",
               "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"]
LAM, S_SOLAR = 3.885, 10.0            # µm; W m-2 µm-1 (monochromatic approximation, fixed in the protocol)
C1, C2 = 1.191042e8, 1.4387752e4      # W µm4 m-2 sr-1; µm K


def get(url, tries=4, **kw):
    for k in range(tries):
        try:
            r = requests.get(url, timeout=(15, 180), **kw)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except Exception:  # noqa: BLE001
            if k == tries - 1:
                return None
            time.sleep(3 * (k + 1))


def s3_keys(prefix: str) -> list[str]:
    r = get(f"{H9}/?list-type=2&prefix={prefix}")
    return re.findall(r"<Key>([^<]+)</Key>", r.text) if r is not None else []


# ------------------------------------------------------------------ stations, truth
def cmd_stations(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for u in ISD_HISTORY:
        r = get(u)
        if r is not None:
            break
    h = pd.read_csv(io.StringIO(r.text), dtype=str)
    h["sid"] = h.USAF + h.WBAN
    jp = h[h.sid.isin(JP)].drop_duplicates("sid").assign(src="isd", name=lambda d: d.sid.map(JP))
    tw = h[h.USAF.isin(TW)].drop_duplicates("USAF").assign(src="codis", sid=lambda d: "TW" + d.USAF,
                                                            name=lambda d: d.USAF.map(TW))
    st = pd.concat([jp, tw])
    st = st.assign(lat=pd.to_numeric(st.LAT), lon=pd.to_numeric(st.LON), elev=pd.to_numeric(st["ELEV(M)"]),
                   country=np.where(st.src == "isd", "JP", "TW"), code=np.where(st.src == "isd", st.sid, st.USAF))
    st = st[["sid", "code", "src", "country", "name", "lat", "lon", "elev"]].reset_index(drop=True)
    st.to_csv(out / "stations.csv", index=False)
    print(st.drop(columns=["lat", "lon"]).to_string(), flush=True)
    assert len(st) == len(JP) + len(TW), "missing stations"


def isd_truth(sid: str) -> pd.DataFrame:
    from mountain_truth import isd_frame
    frames = []
    for y in (2023, 2024, 2025):
        r = get(f"https://noaa-global-hourly-pds.s3.amazonaws.com/{y}/{sid}.csv")
        if r is None:
            continue
        a = pd.read_csv(io.StringIO(r.text), low_memory=False, dtype=str)
        f = isd_frame(a)
        if "AU1" in a:   # METAR obscuration code 2 = fog (protocol: fog report in any present-weather group)
            au = a.assign(hour=pd.to_datetime(a.DATE, errors="coerce").dt.floor("h"))
            au = au[au.AU1.astype(str).str.split(",").str[3].eq("2")].hour
            f.loc[f.hour.isin(au), "fog_wx"] = True
            f["fog"] = f.vis_ok & (f.dist < 1000) & f.fog_wx
        frames.append(pd.DataFrame(dict(t=f.hour.dt.tz_localize("UTC"), vis_km=f.dist / 1000,
                                        fog=f.fog.astype(float).where(f.vis_ok), rh=f.rh)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def codis_truth(code: str) -> pd.DataFrame:
    from concurrent.futures import ThreadPoolExecutor
    from mountain_truth import CODIS, codis_block, _val

    def month(p):
        sess = requests.Session()
        sess.headers.update({"Referer": CODIS + "/StationData", "Origin": CODIS})
        t0 = time.time()
        got = codis_block(sess, code, p.year, p.month, 1)
        print("CODIS", code, p, len(got), f"{time.time() - t0:.0f}s", flush=True)
        return [dict(t=b.get("DataTime"), vis_km=_val(b, "Visibility", "Instantaneous"),
                     rh=_val(b, "RelativeHumidity", "Instantaneous"), rain=_val(b, "Precipitation", "Accumulation"))
                for b in got]
    with ThreadPoolExecutor(3) as ex:
        rows = [r for part in ex.map(month, MONTHS) for r in part]
    d = pd.DataFrame(rows).drop_duplicates("t")
    d["t"] = pd.to_datetime(d.t, utc=True, errors="coerce")
    d["fog"] = ((d.vis_km < 1) & (d.rh >= 95) & ~(d.rain > 0)).astype(float).where(d.vis_km.notna())
    return d[["t", "vis_km", "fog", "rh"]]


def cmd_truth(out: Path, stations: Path, src: str = "all") -> None:
    st = pd.read_csv(stations, dtype={"sid": str, "code": str})
    if src != "all":
        st = st[st.src == src]
    parts = []
    for s in st.itertuples():
        d = isd_truth(s.code) if s.src == "isd" else codis_truth(s.code)
        d.insert(0, "sid", s.sid)
        parts.append(d)
        print("TRUTH", s.sid, s.name, len(d), "fog", int(d.fog.sum()), "vis", int(d.fog.notna().sum()),
              "rh", int(d.rh.notna().sum()), flush=True)
    pd.concat(parts).to_csv(out / f"truth_{src}.csv.gz", index=False)


# ------------------------------------------------------------------ satellite + ERA5
def nav(lon, lat, sub=140.7, cfac=20466275, lfac=20466275, coff=2750.5, loff=2750.5):
    """CGMS fixed-grid row/col (0-based) of the 2 km full disk."""
    r_eq, r_pol, h = 6378.137, 6356.7523, 42164.0
    la, lo = np.radians(lat), np.radians(lon - sub)
    c_lat = np.arctan((r_pol ** 2 / r_eq ** 2) * np.tan(la))
    rl = r_pol / np.sqrt(1 - (r_eq ** 2 - r_pol ** 2) / r_eq ** 2 * np.cos(c_lat) ** 2)
    r1 = h - rl * np.cos(c_lat) * np.cos(lo)
    r2 = -rl * np.cos(c_lat) * np.sin(lo)
    r3 = rl * np.sin(c_lat)
    rn = np.sqrt(r1 ** 2 + r2 ** 2 + r3 ** 2)
    x, y = np.degrees(np.arctan(-r2 / r1)), np.degrees(np.arcsin(-r3 / rn))
    return int(round(loff + y * lfac / 2 ** 16)) - 1, int(round(coff + x * cfac / 2 ** 16)) - 1


def solar_zenith(t: datetime, lon: float, lat: float) -> float:
    doy = t.timetuple().tm_yday
    g = 2 * np.pi / 365 * (doy - 1 + (t.hour - 12) / 24 + t.minute / 1440)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    tst = t.hour * 60 + t.minute + eqt + 4 * lon
    ha = np.radians(tst / 4 - 180)
    la = np.radians(lat)
    cz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return float(np.degrees(np.arccos(np.clip(cz, -1, 1))))


def planck(T):
    return C1 / (LAM ** 5 * (np.exp(C2 / (LAM * np.asarray(T, float))) - 1))


def refl39(bt7, bt13, sza):
    mu = np.cos(np.radians(sza))
    if not np.isfinite(bt7) or not np.isfinite(bt13) or mu <= 0.05:
        return np.nan
    i, b = planck(bt7), planck(bt13)
    den = S_SOLAR * mu / np.pi - b
    return float((i - b) / den) if den > 0 else np.nan


_SHOWN = set()


def l2_windows(t: datetime, pix: dict) -> dict:
    import fsspec
    import h5py
    keys = s3_keys(f"AHI-L2-FLDK-Clouds/{t:%Y/%m/%d/%H%M}/")
    want = {"CMSK": ["CloudMask"], "CPHS": ["CloudPhase"], "CHGT": ["CldTopHght", "CldOptDpth", "CldTopPresLow"]}
    out = {sid: {} for sid in pix}
    fs = fsspec.filesystem("http", block_size=2 ** 20)
    for prod, vars_ in want.items():
        k = [x for x in keys if f"AHI-{prod}_" in x]
        if not k:
            continue
        with fs.open(f"{H9}/{k[0]}") as fh, h5py.File(fh) as f:
            for v in vars_:
                if v not in f:
                    continue
                if v not in _SHOWN:
                    _SHOWN.add(v)
                    a = {kk: f[v].attrs[kk] for kk in f[v].attrs if "flag" in kk.lower() or kk == "_FillValue"}
                    print("ATTRS", v, {kk: (vv.decode() if isinstance(vv, bytes) else str(vv)) for kk, vv in a.items()}, flush=True)
                for sid, (r, c) in pix.items():
                    w = np.asarray(f[v][r - 1:r + 2, c - 1:c + 2], float)
                    w[w <= -998] = np.nan
                    if v in ("CloudMask", "CloudPhase"):
                        w[w < 0] = np.nan
                    out[sid][v] = w
    return out


def l1b_windows(t: datetime, pix: dict, tmp: Path) -> dict:
    from satpy import Scene
    keys = s3_keys(f"AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/")
    sel = [k for k in keys if re.search(r"_B(07|13|15)_FLDK_R\d+_S0(2|3)10\.DAT", k)]
    if len(sel) != 6:
        return {}
    files = []
    for k in sel:
        p = tmp / Path(k).name
        if not p.exists():
            r = get(f"{H9}/{k}")
            if r is None:
                return {}
            p.write_bytes(r.content)
        files.append(str(p))
    sc = Scene(reader="ahi_hsd", filenames=files)
    sc.load(["B07", "B13", "B15"])
    out = {sid: {} for sid in pix}
    for b in ("B07", "B13", "B15"):
        da = sc[b]
        arr = np.asarray(da.values, float)
        area = da.attrs["area"]
        for sid, (lon, lat) in pix.items():
            col, row = area.get_array_indices_from_lonlat(lon, lat)
            col, row = int(col), int(row)
            out[sid][b] = arr[max(row - 1, 0):row + 2, max(col - 1, 0):col + 2]
    for p in files:
        Path(p).unlink(missing_ok=True)
    return out


class Era5:
    def __init__(self, st):
        import xarray as xr
        self.ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None,
                               storage_options={"token": "anon"})
        lats, lons = self.ds.latitude.values, self.ds.longitude.values
        self.idx = {s.sid: (int(np.abs(lats - s.lat).argmin()), int(np.abs(lons - (s.lon % 360)).argmin()))
                    for s in st.itertuples()}

    def at(self, t: datetime) -> dict:
        tt = np.datetime64(t.replace(tzinfo=None), "h")
        out = {}
        for v in ("cloud_base_height", "geopotential_at_surface"):
            for k in range(4):
                try:
                    a = self.ds[v].sel(time=tt).values
                    break
                except Exception:  # noqa: BLE001
                    if k == 3:
                        a = None
                    time.sleep(3)
            for sid, (i, j) in self.idx.items():
                out.setdefault(sid, {})[v] = float(a[i, j]) if a is not None else np.nan
        return out


def cmd_extract(out: Path, stations: Path, month: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "tmp"
    tmp.mkdir(exist_ok=True)
    st = pd.read_csv(stations, dtype={"sid": str, "code": str})
    pix_l2 = {s.sid: nav(s.lon, s.lat) for s in st.itertuples()}
    pix_ll = {s.sid: (s.lon, s.lat) for s in st.itertuples()}
    era = Era5(st)
    p = pd.Period(month, freq="M")
    rows = []
    for d in DAYS:
        for h in HOURS:
            t = datetime(p.year, p.month, d, h, tzinfo=timezone.utc)
            t0 = time.time()
            try:
                l2 = l2_windows(t, pix_l2)
            except Exception as e:  # noqa: BLE001
                print("L2FAIL", t, str(e)[:100], flush=True)
                l2 = {}
            try:
                l1 = l1b_windows(t, pix_ll, tmp)
            except Exception as e:  # noqa: BLE001
                print("L1FAIL", t, str(e)[:100], flush=True)
                l1 = {}
            e5 = era.at(t)
            for s in st.itertuples():
                a, b, e = l2.get(s.sid, {}), l1.get(s.sid, {}), e5.get(s.sid, {})
                sza = solar_zenith(t, s.lon, s.lat)
                row = dict(sid=s.sid, t=t.isoformat(), sza=sza, l2=int(bool(a)), l1=int(bool(b)),
                           cbh_era5=e.get("cloud_base_height"), zsfc_era5=(e.get("geopotential_at_surface") or np.nan) / 9.80665)
                for v, w in a.items():
                    row[f"{v}"] = w[1, 1] if w.shape == (3, 3) else np.nan
                    row[f"{v}_max3"] = np.nanmax(w) if np.isfinite(w).any() else np.nan
                    row[f"{v}_min3"] = np.nanmin(w) if np.isfinite(w).any() else np.nan
                for v, w in b.items():
                    row[v] = w[1, 1] if w.shape == (3, 3) else np.nan
                for k in ("B07", "B13"):
                    row.setdefault(k, np.nan)
                row["btd_13_07"] = row["B13"] - row["B07"]
                row["r39"] = refl39(row["B07"], row["B13"], sza)
                if "CldTopHght" in a and b:      # 3x3 liquid tests for the parallax sensitivity
                    rr = np.array([[refl39(x, y, sza) for x, y in zip(r7, r13)] for r7, r13 in zip(b["B07"], b["B13"])]) \
                        if b["B07"].shape == b["B13"].shape else np.full((3, 3), np.nan)
                    row["r39_max3"] = np.nanmax(rr) if np.isfinite(rr).any() else np.nan
                    d13 = b["B13"] - b["B07"] if b["B07"].shape == b["B13"].shape else np.full((3, 3), np.nan)
                    row["btd_max3"] = np.nanmax(d13) if np.isfinite(d13).any() else np.nan
                rows.append(row)
            print("TIME", t.isoformat(), "l2", int(bool(l2)), "l1", int(bool(l1)), f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(out / f"features_{month}.csv.gz", index=False)


# ------------------------------------------------------------------ score
def metrics(pred, obs) -> dict:
    pred, obs = np.asarray(pred, bool), np.asarray(obs, bool)
    hit, miss = (pred & obs).sum(), (~pred & obs).sum()
    fa, cn = (pred & ~obs).sum(), (~pred & ~obs).sum()
    n = len(obs)
    pod = hit / max(hit + miss, 1)
    pofd = fa / max(fa + cn, 1)
    po = (hit + cn) / max(n, 1)
    pe = (pred.mean() * obs.mean() + (1 - pred.mean()) * (1 - obs.mean())) if n else np.nan
    return dict(n=int(n), events=int(obs.sum()), pod=float(pod), far=float(fa / max(hit + fa, 1)),
                bal_acc=float((pod + 1 - pofd) / 2), kappa=float((po - pe) / (1 - pe)) if n and pe < 1 else np.nan,
                freq_bias=float(pred.sum() / max(obs.sum(), 1)))


def stages(d: pd.DataFrame, base: str = "era5", window: bool = False) -> pd.DataFrame:
    mask = d["CloudMask_max3" if window else "CloudMask"]
    cloudy = mask >= 2
    day, night = d.sza < 85, d.sza > 95
    r39 = d["r39_max3" if window else "r39"]
    btd = d["btd_max3" if window else "btd_13_07"]
    phase = d["CloudPhase"]
    liquid = np.where(day, r39 >= 0.10, np.where(night, btd >= 2.0, phase.isin([1, 2])))
    liquid = pd.Series(liquid, index=d.index) & (day & r39.notna() | night & btd.notna() | ~day & ~night & phase.notna())
    top = d["CldTopHght_max3" if window else "CldTopHght"]
    if base == "era5":
        cb = d.cbh_era5 + d.zsfc_era5
    else:   # adiabatic thickness from IR optical depth, re = 10 µm, Γ = 2 g m-3 km-1
        h_ad = np.sqrt(2 * (2 / 3) * 1e6 * d.CldOptDpth.clip(lower=0) * 10e-6 / 0.002)
        cb = top - h_ad
    inside = (d.elev >= cb - 100) & (d.elev <= top + 100)
    s0 = cloudy
    s1 = cloudy & liquid
    s2 = s1 & inside.fillna(False)
    visible = (~cloudy) | s1
    return pd.DataFrame(dict(S0=s0, S1=s1, S2=s2, visible=visible, day=day, night=night), index=d.index)


def boot_diff(d, a, b, obs, key="kappa", n=10000, seed=0):
    rng = np.random.default_rng(seed)
    blocks = d.sid + "_" + d.t.dt.strftime("%Y%m%d")
    codes, inv = np.unique(blocks, return_inverse=True)
    idx_by = [np.where(inv == k)[0] for k in range(len(codes))]
    out = []
    for _ in range(n // 10):        # 1,000 resamples per call to keep runtime bounded; repeated 10× below
        pick = np.concatenate([idx_by[k] for k in rng.integers(0, len(codes), len(codes))])
        out.append(metrics(b[pick], obs[pick])[key] - metrics(a[pick], obs[pick])[key])
    return out


def cmd_score(inp: Path, stations: Path, truth: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    st = pd.read_csv(stations, dtype={"sid": str, "code": str})
    f = pd.concat([pd.read_csv(x, dtype={"sid": str}) for x in sorted(inp.rglob("features_*.csv.gz"))])
    f["t"] = pd.to_datetime(f.t, utc=True)
    g = pd.concat([pd.read_csv(x, dtype={"sid": str}) for x in sorted(Path(truth).glob("truth_*.csv.gz"))])
    g["t"] = pd.to_datetime(g.t, utc=True, errors="coerce")
    g = g.dropna(subset=["t"]).sort_values("t")
    m = pd.merge_asof(f.sort_values("t"), g, on="t", by="sid", direction="nearest", tolerance=pd.Timedelta("30min"))
    m = m.merge(st[["sid", "name", "country", "elev"]], on="sid")
    m = m[(m.l2 == 1) & (m.l1 == 1) & m.CloudMask.notna()].reset_index(drop=True)
    lines = ["# Satellite contact ablation at mountain stations", "",
             "Protocol: docs/SAT_CONTACT_ABLATION_PLAN.md (fixed before extraction). S0 cloud mask; S1 + liquid top "
             "(day 3.9 µm reflectance ≥ 0.10, night BT10.4−BT3.9 ≥ 2 K); S2 + station inside ERA5 cloud base … Himawari cloud top.", "",
             f"Station-times with satellite data {len(m)} at {m.sid.nunique()} stations; with fog truth {int(m.fog.notna().sum())}, "
             f"fog events {int((m.fog == 1).sum())}; with RH {int(m.rh.notna().sum())}.", ""]
    res = []
    variants = [("primary (pixel, ERA5 base)", "era5", False), ("3×3 window", "era5", True),
                ("adiabatic base (IR τ, re 10 µm)", "adiabatic", False)]
    for vlab, base, win in variants:
        s = stages(m, base, win)
        for target, obs_col, thr in (("fog", "fog", 1), ("RH ≥ 98 %", "rh", 98)):
            for subset_lab, sub in (("all times", pd.Series(True, index=m.index)), ("visible times", s.visible)):
                for period, pm in (("all", pd.Series(True, index=m.index)), ("day", s.day), ("night", s.night)):
                    for ctry in ("all", "JP", "TW"):
                        cm = pd.Series(True, index=m.index) if ctry == "all" else m.country.eq(ctry)
                        sel = m[obs_col].notna() & sub & pm & cm
                        if target == "fog":
                            sel &= m.sid != "47639099999"
                        if sel.sum() < 30:
                            continue
                        obs = (m.loc[sel, obs_col] >= thr).to_numpy()
                        for stage in ("S0", "S1", "S2"):
                            r = metrics(s.loc[sel, stage].to_numpy(), obs)
                            res.append(dict(variant=vlab, target=target, subset=subset_lab, period=period, country=ctry,
                                            stage=stage, visible_share=float(s.visible[m[obs_col].notna() & pm & cm].mean()), **r))
    r = pd.DataFrame(res)
    r.to_csv(out / "scores.csv", index=False)
    # primary differences with station-day block bootstrap
    s = stages(m, "era5", False)
    sel = m.fog.notna() & (m.sid != "47639099999")
    d, obs = m[sel].reset_index(drop=True), (m.loc[sel, "fog"] == 1).to_numpy()
    ss = s[sel].reset_index(drop=True)
    diffs = {}
    for a, b in (("S0", "S1"), ("S1", "S2"), ("S0", "S2")):
        for key in ("kappa", "bal_acc"):
            vals = []
            for rep in range(10):
                vals += boot_diff(d, ss[a].to_numpy(), ss[b].to_numpy(), obs, key, 10000, seed=rep)
            point = metrics(ss[b].to_numpy(), obs)[key] - metrics(ss[a].to_numpy(), obs)[key]
            diffs[f"{b}-{a} {key}"] = (point, *np.percentile(vals, [2.5, 97.5]))
    pri = r[(r.variant.str.startswith("primary")) & (r.target == "fog") & (r.country == "all")]
    lines += ["## Fog, primary variant", "", "|Subset|Period|Stage|n|Events|Hit rate|False alarm|Balanced acc.|κ|Freq. bias|Visible share|",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in pri.itertuples():
        lines.append(f"|{x.subset}|{x.period}|{x.stage}|{x.n}|{x.events}|{x.pod:.2f}|{x.far:.2f}|{x.bal_acc:.2f}|{x.kappa:.2f}|"
                     f"{x.freq_bias:.2f}|{x.visible_share:.2f}|")
    lines += ["", "## Stage differences (fog, all times, all stations; station×day block bootstrap, 10,000 resamples)", "",
              "|Difference|Point|95% interval|", "|---|---:|---|"]
    lines += [f"|{k}|{v[0]:+.3f}|{v[1]:+.3f} to {v[2]:+.3f}|" for k, v in diffs.items()]
    sec = r[(r.subset == "all times") & (r.period == "all") & (r.country == "all")]
    lines += ["", "## All variants and targets (all times, all periods, all stations)", "",
              "|Variant|Target|Stage|n|Events|Hit rate|False alarm|Balanced acc.|κ|", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for x in sec.itertuples():
        lines.append(f"|{x.variant}|{x.target}|{x.stage}|{x.n}|{x.events}|{x.pod:.2f}|{x.far:.2f}|{x.bal_acc:.2f}|{x.kappa:.2f}|")
    by = r[(r.variant.str.startswith("primary")) & (r.target == "fog") & (r.subset == "all times") & (r.period == "all")
           & (r.country != "all")]
    lines += ["", "## Fog by country (primary, all times)", "", "|Country|Stage|n|Events|Hit rate|False alarm|κ|", "|---|---|---:|---:|---:|---:|---:|"]
    lines += [f"|{x.country}|{x.stage}|{x.n}|{x.events}|{x.pod:.2f}|{x.far:.2f}|{x.kappa:.2f}|" for x in by.itertuples()]
    (out / "README.md").write_text("\n".join(lines))
    json.dump({k: list(v) for k, v in diffs.items()}, open(out / "diffs.json", "w"), indent=1)
    print("\n".join(lines), flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["stations", "truth", "extract", "score"])
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--stations", type=Path, default=Path("out/stations.csv"))
    p.add_argument("--month", default="2024-07")
    p.add_argument("--inp", type=Path, default=Path("in"))
    p.add_argument("--truth", type=Path, default=Path("out"))
    p.add_argument("--src", default="all", choices=["all", "isd", "codis"])
    a = p.parse_args(argv)
    if a.cmd == "stations":
        cmd_stations(a.out)
    elif a.cmd == "truth":
        cmd_truth(a.out, a.stations, a.src)
    elif a.cmd == "extract":
        cmd_extract(a.out, a.stations, a.month)
    else:
        cmd_score(a.inp, a.stations, a.truth, a.out)


if __name__ == "__main__":
    main()
