"""Step 0: inventory of mountain fog truth in Japan and Taiwan.

Two sources, judged against a rule fixed before any model comparison:
  jma  - JMA ETRN annual fog days (visual observation) at every official station, 1991-2020
  isd  - NOAA Global Hourly station-hours 2016-2024 (Himawari era): visibility,
         present weather, humidity
  relief - station height relative to Copernicus GLO-90 within 5 km
  summary - merge, judge, write aggregates (no coordinates) and README

Coordinates stay in workflow artifacts only.
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ETRN = "https://www.data.jma.go.jp/stats/etrn"
ISD_HISTORY = ["https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv",
               "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"]
GH = "https://noaa-global-hourly-pds.s3.amazonaws.com/{y}/{sid}.csv"
JMA_YEARS = range(1991, 2021)
ISD_YEARS = range(2016, 2025)
MIN_ELEV_ISD = 250.0

# Rule fixed before any model comparison.
MOUNTAIN_ELEV = 500.0          # m above sea level, or
MOUNTAIN_RISE = 300.0          # m above the 5 km minimum of GLO-90
JMA_MIN_YEARS = 5              # years with a clean fog-day value, 1991-2020
ISD_MIN_YEARS = 3              # qualifying years, 2016-2024
ISD_MIN_VIS = 1000             # valid-visibility station-hours in a year
ISD_MIN_WX_SHARE = 0.5         # share of those with a present-weather group
ISD_MIN_RH = 2000              # station-hours with temperature and dew point
GO_SITES = 10                  # usable Japan+Taiwan mountain sites


# ---------------------------------------------------------------- JMA ETRN
def parse_viewpoints(html: str) -> list[dict]:
    """Stations from an ETRN prefecture map page (viewPoint('s','47401',...))."""
    out = {}
    for argstr in re.findall(r"viewPoint\(([^)]*)\)", html):
        a = re.findall(r"'([^']*)'", argstr)
        if len(a) < 8 or a[0] != "s" or not a[1].isdigit():
            continue
        k = 3
        while k < len(a) and not _num(a[k]):
            k += 1
        nums = [float(x) for x in a[k:k + 5] if _num(x)]
        if len(nums) < 5:
            continue
        lat = nums[0] + nums[1] / 60.0
        lon = nums[2] + nums[3] / 60.0
        end = [x for x in a[k + 5:] if re.fullmatch(r"\d{4}", x)]
        out[a[1]] = dict(block_no=int(a[1]), name=a[2], lat=lat, lon=lon, elev=nums[4],
                         end_year=int(end[-1]) if end else 9999)
    return list(out.values())


def _num(x: str) -> bool:
    try:
        float(x)
        return True
    except ValueError:
        return False


def header_labels(tab) -> tuple[list[str], list]:
    """Column labels of an ETRN table (rowspan/colspan expanded) and its data rows."""
    rows = tab.find_all("tr")
    head, data = [], []
    for tr in rows:
        if tr.find("th") is not None and not tr.find("td"):
            head.append(tr)
        else:
            data.append(tr)
    width = max((sum(int(c.get("colspan", 1)) for c in tr.find_all(["th", "td"])) for tr in rows), default=0)
    labels = [[] for _ in range(width)]
    carry: dict[int, list] = {}
    for tr in head:
        col = 0
        cells = list(tr.find_all(["th", "td"]))
        occupied = {c for c, (n, _) in carry.items() if n > 0}
        for c in sorted(occupied):
            labels[c].append(carry[c][1])
            carry[c] = (carry[c][0] - 1, carry[c][1])
        for cell in cells:
            while col in occupied:
                col += 1
            cs, rs = int(cell.get("colspan", 1)), int(cell.get("rowspan", 1))
            txt = cell.get_text(strip=True)
            for k in range(cs):
                if col + k < width:
                    labels[col + k].append(txt)
                    if rs > 1:
                        carry[col + k] = (rs - 1, txt)
            col += cs
    return ["/".join(x) for x in labels], data


def parse_value(s: str) -> tuple[float, str]:
    """ETRN cell -> (value, flag). ')' quasi-normal, ']' insufficient, other marks bad."""
    s = s.strip()
    flag = ""
    for mark in (")", "]", "#", "*"):
        if mark in s:
            flag += mark
            s = s.replace(mark, "")
    s = s.strip()
    if not s or s in ("--", "///", "×", "x") or not _num(s):
        return np.nan, flag or "missing"
    return float(s), flag


_SHOWN: list = []


def fog_days_table(html: str) -> pd.DataFrame:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    tab = soup.select_one("#tablefix1")
    if tab is None:
        return pd.DataFrame()
    labels, data = header_labels(tab)
    idx = [i for i, l in enumerate(labels) if l.split("/")[-1] in ("霧", "霧日数")]
    if not idx:
        idx = [i for i, l in enumerate(labels) if "霧" in l]
    if len(idx) != 1:
        raise ValueError(f"fog column ambiguous: {labels}")
    j = idx[0]
    if not _SHOWN:
        _SHOWN.append(1)
        print("LABELS", labels, "| fog column", j, flush=True)
        if data:
            print("ROW0", [c.get_text(strip=True) for c in data[0].find_all(["td", "th"])], flush=True)
    rows = []
    for tr in data:
        cells = [c.get_text(strip=True) for c in tr.find_all(["td", "th"])]
        if len(cells) != len(labels):
            continue
        y = re.sub(r"\D", "", cells[0])
        if len(y) != 4:
            continue
        v, f = parse_value(cells[j])
        rows.append(dict(year=int(y), fog_days=v, flag=f))
    return pd.DataFrame(rows)


def get(url: str, tries: int = 4, sleep: float = 1.0):
    import requests
    for k in range(tries):
        try:
            time.sleep(sleep)
            r = requests.get(url, timeout=40)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                print("GETFAIL", url, str(e)[:80], flush=True)
                return None
            time.sleep(3 * (k + 1))


def cmd_jma(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    top = get(f"{ETRN}/select/prefecture00.php")
    precs = sorted({int(p) for p in re.findall(r"prec_no=(\d+)", top.content.decode("utf-8", "replace"))})
    precs = [p for p in precs if p < 99]
    print("prefectures", len(precs), flush=True)
    st = {}
    for p in precs:
        r = get(f"{ETRN}/select/prefecture.php?prec_no={p}&block_no=&year=&month=&day=&view=")
        if r is None:
            continue
        for s in parse_viewpoints(r.content.decode("utf-8", "replace")):
            s["prec_no"] = p
            st.setdefault(s["block_no"], s)
    st = pd.DataFrame(st.values()).sort_values("block_no")
    st.to_csv(out / "jma_stations.csv", index=False)
    print("JMA official stations", len(st), flush=True)
    rows, status = [], []
    for s in st.itertuples():
        url = (f"{ETRN}/view/annually_s.php?prec_no={s.prec_no}&block_no={s.block_no}"
               f"&year=2000&month=1&day=1&view=a4")
        r = get(url)
        try:
            t = fog_days_table(r.content.decode("utf-8", "replace")) if r is not None else pd.DataFrame()
            msg = "ok" if len(t) else "empty"
        except Exception as e:  # noqa: BLE001
            t, msg = pd.DataFrame(), f"error:{str(e)[:60]}"
        status.append(dict(block_no=s.block_no, status=msg, rows=len(t)))
        if len(t):
            t["block_no"] = s.block_no
            rows.append(t)
        clean = t[(t.year.between(1991, 2020)) & t.fog_days.notna() & (t.flag.isin(["", ")"]))] if len(t) else t
        print("JMA", s.block_no, s.name, s.elev, msg, len(clean), flush=True)
    pd.concat(rows).to_csv(out / "jma_fogdays.csv", index=False)
    pd.DataFrame(status).to_csv(out / "jma_status.csv", index=False)


# ---------------------------------------------------------------- NOAA ISD
def isd_stations() -> pd.DataFrame:
    for u in ISD_HISTORY:
        r = get(u, sleep=0)
        if r is not None:
            h = pd.read_csv(io.StringIO(r.text), dtype=str)
            break
    else:
        raise SystemExit("isd-history unavailable")
    h["elev"] = pd.to_numeric(h["ELEV(M)"], errors="coerce")
    h["lat"] = pd.to_numeric(h["LAT"], errors="coerce")
    h["lon"] = pd.to_numeric(h["LON"], errors="coerce")
    tw = h[h.CTRY.eq("TW") | h["STATION NAME"].astype(str).str.contains("ALISHAN|YUSHAN|YU SHAN|SUN MOON|ANBU|LANYU", regex=True)]
    print("TW diag: rows", len(tw), "END>=2017", int((tw.END >= "20170101").sum()),
          "elev>=250", int((tw.elev >= MIN_ELEV_ISD).sum()), flush=True)
    for r in tw[tw.elev >= 200].itertuples():
        print("TWST", r.USAF, r.WBAN, r._3, r.CTRY, r.elev, r.BEGIN, r.END, flush=True)
    h = h[h.CTRY.isin(["JA", "TW"]) & (h.END >= "20170101") & (h.elev >= MIN_ELEV_ISD) & (h.elev < 9000)]
    h["sid"] = h.USAF + h.WBAN
    h = h.rename(columns={"STATION NAME": "name", "CTRY": "ctry"})
    return h[["sid", "USAF", "WBAN", "name", "ctry", "lat", "lon", "elev", "BEGIN", "END"]].drop_duplicates("sid")


def _code(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str[:2], errors="coerce")


def _temp(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s.astype(str).str[:5], errors="coerce")
    q = s.astype(str).str[6:7]
    return (v / 10.0).where((v.abs() < 900) & ~q.isin(list("2367")))


def isd_frame(a: pd.DataFrame) -> pd.DataFrame:
    """One row per station-hour with visibility, present weather, RH and fog flags."""
    vis = a["VIS"].astype(str) if "VIS" in a else pd.Series("", index=a.index)
    dist = pd.to_numeric(vis.str[:6], errors="coerce")
    vq = vis.str[7:8]
    vis_ok = dist.notna() & (dist < 999999) & ~vq.isin(list("2367"))
    mw = _code(a["MW1"]) if "MW1" in a else pd.Series(np.nan, index=a.index)
    aw = _code(a["AW1"]) if "AW1" in a else pd.Series(np.nan, index=a.index)
    t = _temp(a["TMP"]) if "TMP" in a else pd.Series(np.nan, index=a.index)
    td = _temp(a["DEW"]) if "DEW" in a else pd.Series(np.nan, index=a.index)
    rh = 100 * np.exp(17.625 * td / (243.04 + td) - 17.625 * t / (243.04 + t))
    f = pd.DataFrame(dict(
        hour=pd.to_datetime(a["DATE"], errors="coerce").dt.floor("h"),
        rtype=a.get("REPORT_TYPE", pd.Series("", index=a.index)).astype(str).str.strip(),
        vis_ok=vis_ok, dist=dist.where(vis_ok), mw=mw, aw=aw, rh=rh.clip(upper=100)))
    f["wx"] = f.mw.notna() | f.aw.notna()
    f["fog_wx"] = f.mw.between(41, 49) | f.aw.between(30, 35)
    f["fog"] = f.vis_ok & (f.dist < 1000) & f.fog_wx
    f["score"] = f.vis_ok.astype(int) * 2 + f.wx.astype(int) + f.rh.notna().astype(int)
    f = f.dropna(subset=["hour"]).sort_values(["hour", "score"], ascending=[True, False])
    return f.drop_duplicates("hour")


def isd_year(sid: str, y: int) -> dict | None:
    r = get(GH.format(y=y, sid=sid), tries=3, sleep=0)
    if r is None:
        return None
    try:
        a = pd.read_csv(io.StringIO(r.text), low_memory=False, dtype=str)
        f = isd_frame(a)
    except Exception as e:  # noqa: BLE001
        print("ISDFAIL", sid, y, str(e)[:80], flush=True)
        return None
    nv = int(f.vis_ok.sum())
    return dict(sid=sid, year=y, hours=len(f), vis=nv, wx=int((f.vis_ok & f.wx).sum()),
                manual_wx=int(f.mw.notna().sum()), rh=int(f.rh.notna().sum()),
                fog=int(f.fog.sum()), lowvis=int((f.vis_ok & (f.dist < 1000)).sum()),
                lowvis_wx=int((f.vis_ok & (f.dist < 1000) & f.wx).sum()),
                rh98=int((f.rh >= 98).sum()), synop=int(f.rtype.eq("FM-12").sum()),
                metar=int(f.rtype.isin(["FM-15", "FM-16"]).sum()),
                distinct_utc_hours=int(f.hour.dt.hour.nunique()))


def cmd_isd(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    st = isd_stations()
    st.to_csv(out / "isd_stations.csv", index=False)
    print("ISD candidates", len(st), st.ctry.value_counts().to_dict(), flush=True)
    jobs = [(s, y) for s in st.sid for y in ISD_YEARS]
    with ThreadPoolExecutor(8) as ex:
        res = [r for r in ex.map(lambda j: isd_year(*j), jobs) if r]
    d = pd.DataFrame(res)
    d.to_csv(out / "isd_years.csv", index=False)
    for r in d.groupby("sid").sum(numeric_only=True).itertuples():
        print("ISD", r.Index, int(r.vis), int(r.wx), int(r.rh), int(r.fog), flush=True)


# ---------------------------------------------------------------- Taiwan CWA CODiS
CODIS = "https://codis.cwa.gov.tw"
CODIS_STATIONS = ["467530", "467550", "467650", "466910", "466930"]  # Alishan, Yushan, Sun Moon Lake, Anbu, Zhuzihu


_CODIS_META: dict = {}


def codis_block(sess, st: str, y: int, m: int, k: int) -> list:
    import calendar
    end = m + k - 1
    payload = dict(type="report_date", date=f"{y}-{m:02d}-01T00:00:00+08:00", start=f"{y}-{m:02d}-01T00:00:00",
                   end=f"{y}-{end:02d}-{calendar.monthrange(y, end)[1]}T23:59:59", stn_ID=st, stn_type="cwb",
                   more="", item="")
    for i in range(3):
        try:
            time.sleep(1)
            r = sess.post(CODIS + "/api/station", data=payload, timeout=(10, 45))
            r.raise_for_status()
            a = r.json()["data"][0]
            assert a["StationID"] == st
            if st not in _CODIS_META:
                _CODIS_META[st] = {k2: v for k2, v in a.items() if k2 != "dts"}
                print("CODISMETA", st, str(_CODIS_META[st])[:300], flush=True)
            return a["dts"]
        except Exception as e:  # noqa: BLE001
            if i == 2:
                print("CODISFAIL", st, y, m, k, repr(e)[-300:], flush=True)
                return []
            time.sleep(3 * (i + 1))


def _val(b: dict, key: str, sub: str):
    try:
        v = float(b[key][sub])
        return v if v >= 0 else np.nan
    except (KeyError, TypeError, ValueError):
        return np.nan


def cmd_codis(out: Path) -> None:
    import requests
    out.mkdir(parents=True, exist_ok=True)
    for u in ISD_HISTORY:
        r = get(u, sleep=0)
        if r is not None:
            h = pd.read_csv(io.StringIO(r.text), dtype=str)
            break
    meta = h[h.USAF.isin(CODIS_STATIONS)].drop_duplicates("USAF")
    meta = meta.assign(sid="TW" + meta.USAF, name=meta["STATION NAME"], ctry="TW",
                       lat=pd.to_numeric(meta.LAT), lon=pd.to_numeric(meta.LON), elev=pd.to_numeric(meta["ELEV(M)"]))
    meta[["sid", "USAF", "name", "ctry", "lat", "lon", "elev"]].to_csv(out / "codis_stations.csv", index=False)
    print("CODiS stations with metadata", len(meta), list(meta.name), flush=True)
    import threading
    lock, res = threading.Lock(), []

    def station(st: str) -> None:
        sess = requests.Session()
        sess.headers.update({"Referer": CODIS + "/StationData", "Origin": CODIS})
        for y in ISD_YEARS:
            t0, rows = time.time(), []
            for m in range(1, 13):
                rows += codis_block(sess, st, y, m, 1)
            if not rows:
                continue
            f = pd.DataFrame(dict(
                t=[b.get("DataTime") for b in rows],
                vis=[_val(b, "Visibility", "Instantaneous") for b in rows],
                rh=[_val(b, "RelativeHumidity", "Instantaneous") for b in rows],
                rain=[_val(b, "Precipitation", "Accumulation") for b in rows])).drop_duplicates("t")
            f["t"] = pd.to_datetime(f.t, errors="coerce", utc=True)
            f = f[f.t.dt.tz_convert("Asia/Taipei").dt.year == y]
            vis_ok = f.vis.notna()
            low = vis_ok & (f.vis < 1)
            fog = low & (f.rh >= 95) & ~(f.rain > 0)
            d = dict(sid="TW" + st, year=y, hours=len(f), vis=int(vis_ok.sum()), lowvis=int(low.sum()),
                     rh=int(f.rh.notna().sum()), rh98=int((f.rh >= 98).sum()), fog=int(fog.sum()),
                     rain_known=int(f.rain.notna().sum()))
            with lock:
                res.append(d)
                pd.DataFrame(res).to_csv(out / "codis_years.csv", index=False)
            print("CODIS", *d.values(), f"{time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(3) as ex:
        list(ex.map(station, CODIS_STATIONS))
    pd.DataFrame([dict(sid="TW" + k, **{kk: str(vv) for kk, vv in v.items()}) for k, v in _CODIS_META.items()]).to_csv(
        out / "codis_response_meta.csv", index=False)
    pd.DataFrame(res).to_csv(out / "codis_years.csv", index=False)


def judge_codis(st: pd.DataFrame, yrs: pd.DataFrame, rel: pd.DataFrame) -> pd.DataFrame:
    rel = rel[rel.src == "codis"].rename(columns={"key": "sid"}).drop(columns=["src"])
    yrs = yrs.assign(vis_year=lambda d: d.vis >= ISD_MIN_VIS, rh_year=lambda d: d.rh >= ISD_MIN_RH)
    g = yrs.groupby("sid").agg(vis_years=("vis_year", "sum"), rh_years=("rh_year", "sum"), vis=("vis", "sum"),
                               rh=("rh", "sum"), fog=("fog", "sum"), rh98=("rh98", "sum"))
    t = st.merge(rel, on="sid", how="left").merge(g, on="sid", how="left").fillna({c: 0 for c in g.columns})
    t["rise5"] = t.elev - t.dem_min5
    t["mountain"] = is_mountain(t.elev, t.dem_min5)
    t["contact"] = t.rise5 >= MOUNTAIN_RISE
    t["usable"] = t.mountain & (t.vis_years >= ISD_MIN_YEARS)
    t["fog_pct"] = 100 * t.fog / t.vis.where(t.vis > 0)
    t["rh98_pct"] = 100 * t.rh98 / t.rh.where(t.rh > 0)
    return t


# ---------------------------------------------------------------- relief
def glo90(w: int, s: int) -> str:
    n = f"Copernicus_DSM_COG_30_{'N' if s >= 0 else 'S'}{abs(s):02d}_00_{'E' if w >= 0 else 'W'}{abs(w):03d}_00_DEM"
    return f"https://copernicus-dem-90m.s3.amazonaws.com/{n}/{n}.tif"


def relief_at(lon: float, lat: float, radius_km: float = 5.0) -> dict:
    import rasterio as rio
    from rasterio.windows import from_bounds
    dy = radius_km / 111.0
    dx = dy / np.cos(np.radians(lat))
    vals, near = [], np.nan
    for w in range(int(np.floor(lon - dx)), int(np.floor(lon + dx)) + 1):
        for s in range(int(np.floor(lat - dy)), int(np.floor(lat + dy)) + 1):
            try:
                with rio.open(glo90(w, s)) as src:
                    win = from_bounds(lon - dx, lat - dy, lon + dx, lat + dy, src.transform).round_offsets().round_lengths()
                    z = src.read(1, window=win, boundless=True, fill_value=-9999).astype(float)
                    tr = src.window_transform(win)
                    rows, cols = np.indices(z.shape)
                    x = tr.c + (cols + 0.5) * tr.a
                    yv = tr.f + (rows + 0.5) * tr.e
                    dkm = np.hypot((x - lon) / dx, (yv - lat) / dy) * radius_km
                    m = (z > -1000) & (dkm <= radius_km)
                    vals.append(z[m])
                    if m.any():
                        k = np.argmin(np.where(m, dkm, np.inf))
                        if dkm.flat[k] < 0.1:
                            near = float(z.flat[k])
            except Exception:  # noqa: BLE001  (ocean tiles do not exist)
                continue
    v = np.concatenate(vals) if vals else np.array([])
    if not len(v):
        return dict(dem=np.nan, dem_min5=np.nan, dem_max5=np.nan, dem_mean5=np.nan)
    return dict(dem=near, dem_min5=float(v.min()), dem_max5=float(v.max()), dem_mean5=float(v.mean()))


def cmd_relief(jma: Path, isd: Path, out: Path, codis: Path | None = None) -> None:
    pts = []
    if codis is not None and (codis / "codis_stations.csv").exists():
        c = pd.read_csv(codis / "codis_stations.csv", dtype={"sid": str})
        pts += [("codis", r.sid, r.lon, r.lat) for r in c.itertuples()]
    f = jma / "jma_stations.csv"
    if f.exists():
        j = pd.read_csv(f)
        pts += [("jma", str(r.block_no), r.lon, r.lat) for r in j.itertuples()]
    f = isd / "isd_stations.csv"
    if f.exists():
        i = pd.read_csv(f, dtype={"sid": str})
        pts += [("isd", r.sid, r.lon, r.lat) for r in i.itertuples()]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda p: dict(src=p[0], key=p[1], **relief_at(p[2], p[3])), pts))
    pd.DataFrame(res).to_csv(out / "relief.csv", index=False)
    print("relief points", len(res), flush=True)


# ---------------------------------------------------------------- summary
def is_mountain(elev: pd.Series, dem_min5: pd.Series) -> pd.Series:
    return (elev >= MOUNTAIN_ELEV) | ((elev - dem_min5) >= MOUNTAIN_RISE)


def judge_jma(st: pd.DataFrame, fd: pd.DataFrame, rel: pd.DataFrame) -> pd.DataFrame:
    rel = rel[rel.src == "jma"].assign(block_no=lambda d: d.key.astype(int)).drop(columns=["src", "key"])
    clean = fd[fd.year.between(1991, 2020) & fd.fog_days.notna() & fd.flag.fillna("").isin(["", ")"])]
    g = clean.groupby("block_no").agg(years=("year", "nunique"), first=("year", "min"), last=("year", "max"),
                                      fog_days_mean=("fog_days", "mean"))
    t = st.merge(rel, on="block_no", how="left").merge(g, on="block_no", how="left")
    t["years"] = t.years.fillna(0).astype(int)
    t["rise5"] = t.elev - t.dem_min5
    t["mountain"] = is_mountain(t.elev, t.dem_min5)
    t["usable"] = t.mountain & (t.years >= JMA_MIN_YEARS)
    t["contact"] = t.rise5 >= MOUNTAIN_RISE
    return t


def judge_isd(st: pd.DataFrame, yrs: pd.DataFrame, rel: pd.DataFrame) -> pd.DataFrame:
    rel = rel[rel.src == "isd"].rename(columns={"key": "sid"}).drop(columns=["src"])
    yrs = yrs.copy()
    yrs["vis_year"] = (yrs.vis >= ISD_MIN_VIS) & (yrs.wx >= ISD_MIN_WX_SHARE * yrs.vis)
    yrs["rh_year"] = yrs.rh >= ISD_MIN_RH
    # Amendment A1 (before any model comparison): SYNOP omits the ww group when nothing significant
    # is happening, so require weather coding on low-visibility hours instead of on all hours.
    lw = yrs["lowvis_wx"] if "lowvis_wx" in yrs else 0
    yrs["vis_year_a1"] = (yrs.vis >= ISD_MIN_VIS) & (lw >= ISD_MIN_WX_SHARE * yrs.lowvis)
    g = yrs.groupby("sid").agg(vis_years=("vis_year", "sum"), rh_years=("rh_year", "sum"),
                               vis_years_a1=("vis_year_a1", "sum"), lowvis=("lowvis", "sum"),
                               vis=("vis", "sum"), wx=("wx", "sum"), manual_wx=("manual_wx", "sum"),
                               rh=("rh", "sum"), fog=("fog", "sum"), rh98=("rh98", "sum"),
                               synop=("synop", "sum"), metar=("metar", "sum"))
    t = st.merge(rel, on="sid", how="left").merge(g, on="sid", how="left").fillna(
        {c: 0 for c in g.columns})
    t["rise5"] = t.elev - t.dem_min5
    t["mountain"] = is_mountain(t.elev, t.dem_min5)
    t["usable_vis"] = t.mountain & (t.vis_years >= ISD_MIN_YEARS)
    t["usable_rh"] = t.mountain & (t.rh_years >= ISD_MIN_YEARS)
    t["usable_vis_a1"] = t.mountain & (t.vis_years_a1 >= ISD_MIN_YEARS)
    t["contact"] = (t.elev - t.dem_min5) >= MOUNTAIN_RISE
    t["fog_pct"] = 100 * t.fog / t.vis.where(t.vis > 0)
    t["rh98_pct"] = 100 * t.rh98 / t.rh.where(t.rh > 0)
    return t


def cmd_summary(jma: Path, isd: Path, rel: Path, out: Path, codis: Path | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    relief = pd.read_csv(rel / "relief.csv", dtype={"key": str})
    lines = ["# Mountain fog truth inventory, Japan and Taiwan (step 0)", ""]
    lines += [f"Rule fixed before any model comparison: mountain = elevation ≥ {MOUNTAIN_ELEV:.0f} m or "
              f"≥ {MOUNTAIN_RISE:.0f} m above the GLO-90 minimum within 5 km. JMA usable = ≥ {JMA_MIN_YEARS} clean annual "
              f"fog-day values 1991–2020 (no mark or ')' only). ISD usable = ≥ {ISD_MIN_YEARS} years 2016–2024 with "
              f"≥ {ISD_MIN_VIS} valid-visibility station-hours and present weather on ≥ {ISD_MIN_WX_SHARE:.0%} of them "
              f"(RH route: ≥ {ISD_MIN_RH} hours with temperature and dew point). Go if ≥ {GO_SITES} usable sites.", ""]
    keep = lambda d, cols: d[[c for c in cols if c in d]]  # noqa: E731
    if (jma / "jma_stations.csv").exists():
        j = judge_jma(pd.read_csv(jma / "jma_stations.csv"), pd.read_csv(jma / "jma_fogdays.csv"), relief)
        keep(j, ["block_no", "name", "elev", "rise5", "end_year", "years", "first", "last", "fog_days_mean",
                 "mountain", "usable"]).to_csv(out / "jma_inventory.csv", index=False)
        u = j[j.usable].sort_values("elev", ascending=False)
        lines += [f"## JMA annual fog days 1991–2020 (climatology backbone)", "",
                  f"Official stations {len(j)}, with any clean value {int((j.years > 0).sum())}, mountain {int(j.mountain.sum())}, "
                  f"**usable mountain {len(u)}** → {'GO' if len(u) >= GO_SITES else 'NO-GO'}; of these, rising ≥ {MOUNTAIN_RISE:.0f} m "
                  f"above the 5 km minimum (slope/summit contact sites): {int(u.contact.sum())}", "",
                  "|Block|Name|Elev m|Rise 5 km m|Contact|Years|Span|Fog days/yr|", "|---|---|---:|---:|---|---:|---|---:|"]
        lines += [f"|{r.block_no}|{r.name}|{r.elev:.0f}|{r.rise5:.0f}|{'yes' if r.contact else ''}|{r.years}|{int(r.first)}–{int(r.last)}|{r.fog_days_mean:.1f}|"
                  for r in u.itertuples()]
        lines.append("")
    if (isd / "isd_stations.csv").exists():
        i = judge_isd(pd.read_csv(isd / "isd_stations.csv", dtype={"sid": str}),
                      pd.read_csv(isd / "isd_years.csv", dtype={"sid": str}), relief)
        keep(i, ["sid", "name", "ctry", "elev", "rise5", "contact", "vis_years", "vis_years_a1", "rh_years", "lowvis", "vis", "wx", "manual_wx", "rh",
                 "fog", "fog_pct", "rh98_pct", "synop", "metar", "mountain", "usable_vis", "usable_vis_a1", "usable_rh"]).to_csv(
            out / "isd_inventory.csv", index=False)
        for route, col in (("visibility + present weather, rule as fixed", "usable_vis"),
                           ("visibility + present weather, amendment A1 (weather coded on ≥ 50% of hours below 1 km)", "usable_vis_a1"),
                           ("humidity", "usable_rh")):
            u = i[i[col]].sort_values("elev", ascending=False)
            lines += [f"## NOAA hourly 2016–2024, {route} (Himawari era)", "",
                      f"Candidates ≥ {MIN_ELEV_ISD:.0f} m {len(i)}, mountain {int(i.mountain.sum())}, "
                      f"**usable {len(u)}** (JP {int((u.ctry == 'JA').sum())}, TW {int((u.ctry == 'TW').sum())}) → "
                      f"{'GO' if len(u) >= GO_SITES else 'NO-GO'}; contact sites {int(u.contact.sum())}", "",
                      "|ID|Name|Ctry|Elev m|Rise 5 km m|Contact|Years|Vis hours|Fog %|RH≥98 %|", "|---|---|---|---:|---:|---|---:|---:|---:|---:|"]
            yc = {"usable_vis": "vis_years", "usable_vis_a1": "vis_years_a1"}.get(col, "rh_years")
            lines += [f"|{r.sid}|{r.name}|{r.ctry}|{r.elev:.0f}|{r.rise5:.0f}|{'yes' if r.contact else ''}|{int(getattr(r, yc))}|{int(r.vis)}|"
                      f"{r.fog_pct:.2f}|{r.rh98_pct:.1f}|" for r in u.itertuples()]
            lines.append("")
    if codis is not None and (codis / "codis_years.csv").exists():
        c = judge_codis(pd.read_csv(codis / "codis_stations.csv", dtype={"sid": str}),
                        pd.read_csv(codis / "codis_years.csv", dtype={"sid": str}), relief)
        keep(c, ["sid", "name", "elev", "rise5", "contact", "vis_years", "rh_years", "vis", "rh", "fog", "fog_pct",
                 "rh98_pct", "mountain", "usable"]).to_csv(out / "codis_inventory.csv", index=False)
        u = c[c.usable].sort_values("elev", ascending=False)
        lines += ["## Taiwan CWA CODiS hourly 2016–2024 (Himawari era; fog = visibility < 1 km, RH ≥ 95 %, no rain)", "",
                  f"Stations {len(c)}, **usable {len(u)}**, contact sites {int(u.contact.sum())}", "",
                  "|ID|Name|Elev m|Rise 5 km m|Contact|Years|Vis hours|Fog %|RH≥98 %|", "|---|---|---:|---:|---|---:|---:|---:|---:|"]
        lines += [f"|{r.sid}|{r.name}|{r.elev:.0f}|{r.rise5:.0f}|{'yes' if r.contact else ''}|{int(r.vis_years)}|{int(r.vis)}|"
                  f"{r.fog_pct:.2f}|{r.rh98_pct:.1f}|" for r in c.sort_values("elev", ascending=False).itertuples()]
        lines.append("")
    (out / "README.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("jma"); a.add_argument("--out", type=Path, default=Path("out/jma"))
    a = sub.add_parser("isd"); a.add_argument("--out", type=Path, default=Path("out/isd"))
    a = sub.add_parser("codis"); a.add_argument("--out", type=Path, default=Path("out/codis"))
    a = sub.add_parser("relief")
    for k in ("jma", "isd", "out", "codis"):
        a.add_argument(f"--{k}", type=Path, default=Path(f"out/{k}" if k != "out" else "out"))
    a = sub.add_parser("summary")
    for k in ("jma", "isd", "rel", "out", "codis"):
        a.add_argument(f"--{k}", type=Path, default=Path({"rel": "out", "out": "out/summary"}.get(k, f"out/{k}")))
    a = p.parse_args(argv)
    if a.cmd == "jma":
        cmd_jma(a.out)
    elif a.cmd == "isd":
        cmd_isd(a.out)
    elif a.cmd == "codis":
        cmd_codis(a.out)
    elif a.cmd == "relief":
        cmd_relief(a.jma, a.isd, a.out, a.codis)
    else:
        cmd_summary(a.jma, a.isd, a.rel, a.out, a.codis)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
