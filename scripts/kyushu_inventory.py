"""Kyushu (incl. Yakushima) high-precision fog: input and truth inventory.

  msm      - JMA MSM 5 km GRIB2 archive (Kyoto Univ. RISH): reachability and size by year
  himawari - NOAA AWS Himawari-8/9 full-disk bands B03 (0.5 km), B07/B13/B15 (2 km)
  amedas   - every Kyushu AMeDAS/official station from ETRN, humidity availability on fixed days,
             relief from GLO-90 (5 km)
  summary  - aggregates without coordinates
"""
from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mountain_truth import ETRN, _num, get, header_labels, parse_value, relief_at  # noqa: E402

KYUSHU_PREC = {82: "福岡", 83: "大分", 84: "長崎", 85: "佐賀", 86: "熊本", 87: "宮崎", 88: "鹿児島"}
BBOX = (129.0, 30.0, 132.2, 34.3)          # lon/lat; includes Yakushima, excludes Amami
RISH = "http://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original"
CHECK_DAYS = ["2019-07-15", "2021-07-15", "2022-01-15", "2024-07-15"]


def head_size(url: str):
    import requests
    try:
        r = requests.head(url, timeout=40, allow_redirects=True)
        return r.status_code, int(r.headers.get("Content-Length", -1))
    except Exception as e:  # noqa: BLE001
        return f"err:{str(e)[:40]}", -1


def cmd_msm(out: Path) -> None:
    rows = []
    for d in ["2008-07-15", "2012-07-15", "2016-07-15", "2020-07-15", "2024-07-15"]:
        y, m, dd = d.split("-")
        for lev in ("Lsurf", "L-pall"):
            for fh in ("FH00-15", "FH00-03"):
                url = f"{RISH}/{y}/{m}/{dd}/Z__C_RJTD_{y}{m}{dd}000000_MSM_GPV_Rjp_{lev}_{fh}_grib2.bin"
                st, size = head_size(url)
                rows.append(dict(date=d, level=lev, fh=fh, status=st, mbytes=round(size / 1e6, 1)))
                print("MSM", d, lev, fh, st, size, flush=True)
    pd.DataFrame(rows).to_csv(out / "msm.csv", index=False)


def cmd_himawari(out: Path) -> None:
    import requests
    rows = []
    for bucket, d in (("noaa-himawari8", "2016/07/15"), ("noaa-himawari8", "2021/07/15"),
                      ("noaa-himawari9", "2024/07/15")):
        prefix = f"AHI-L1b-FLDK/{d}/0300/"
        r = requests.get(f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={prefix}", timeout=60)
        keys = re.findall(r"<Key>([^<]+)</Key>", r.text)
        sizes = [int(s) for s in re.findall(r"<Size>(\d+)</Size>", r.text)]
        for band in ("B03", "B07", "B13", "B15"):
            k = [(kk, s) for kk, s in zip(keys, sizes) if f"_{band}_" in kk]
            rows.append(dict(bucket=bucket, date=d, band=band, segments=len(k), mbytes=round(sum(s for _, s in k) / 1e6, 1)))
            print("AHI", bucket, d, band, len(k), flush=True)
    pd.DataFrame(rows).to_csv(out / "himawari.csv", index=False)


def parse_points(html: str) -> list[dict]:
    out = {}
    for argstr in re.findall(r"viewPoint\(([^)]*)\)", html):
        a = re.findall(r"'([^']*)'", argstr)
        if len(a) < 9 or a[0] not in ("s", "a"):
            continue
        k = 3
        while k < len(a) and not _num(a[k]):
            k += 1
        nums = [float(x) for x in a[k:k + 5] if _num(x)]
        if len(nums) < 5:
            continue
        end = [x for x in a[k + 5:] if re.fullmatch(r"\d{4}", x)]
        out[(a[0], a[1])] = dict(kind=a[0], block_no=a[1], name=a[2], lat=nums[0] + nums[1] / 60,
                                 lon=nums[2] + nums[3] / 60, elev=nums[4],
                                 flags="".join(a[k + 5:k + 11]), end_year=int(end[-1]) if end else 9999)
    return list(out.values())


def humidity_hours(html: str) -> int:
    from bs4 import BeautifulSoup
    tab = BeautifulSoup(html, "html.parser").select_one("#tablefix1")
    if tab is None:
        return -1
    labels, data = header_labels(tab)
    idx = [i for i, l in enumerate(labels) if "湿度" in l]
    if not idx:
        return 0
    j, n = idx[0], 0
    for tr in data:
        cells = [c.get_text(strip=True) for c in tr.find_all(["td", "th"])]
        if len(cells) == len(labels) and np.isfinite(parse_value(cells[j])[0]):
            n += 1
    return n


def cmd_amedas(out: Path) -> None:
    st = []
    for p in KYUSHU_PREC:
        r = get(f"{ETRN}/select/prefecture.php?prec_no={p}&block_no=&year=&month=&day=&view=")
        for s in parse_points(r.content.decode("utf-8", "replace")):
            s["prec_no"] = p
            st.append(s)
    st = pd.DataFrame(st).drop_duplicates(["kind", "block_no"])
    st = st[(st.lon.between(BBOX[0], BBOX[2])) & (st.lat.between(BBOX[1], BBOX[3])) & (st.end_year >= 2021)]
    print("Kyushu active stations", len(st), st.kind.value_counts().to_dict(), flush=True)
    res = []
    for s in st.itertuples():
        page = "hourly_s1" if s.kind == "s" else "hourly_a1"
        row = dict(kind=s.kind, block_no=s.block_no)
        for d in reversed(CHECK_DAYS):          # latest first; skip older days if no humidity now
            y, m, dd = (int(x) for x in d.split("-"))
            key = "rh_" + d.replace("-", "")
            if d != CHECK_DAYS[-1] and row["rh_" + CHECK_DAYS[-1].replace("-", "")] <= 0:
                row[key] = 0
                continue
            r = get(f"{ETRN}/view/{page}.php?prec_no={s.prec_no}&block_no={s.block_no}&year={y}&month={m}&day={dd}&view=",
                    sleep=0.6)
            row[key] = humidity_hours(r.content.decode("utf-8", "replace")) if r is not None else -1
        res.append(row)
        print("STN", s.kind, s.block_no, s.name, s.elev, *[row["rh_" + d.replace("-", "")] for d in CHECK_DAYS], flush=True)
    st = st.merge(pd.DataFrame(res), on=["kind", "block_no"])
    with ThreadPoolExecutor(8) as ex:
        rel = list(ex.map(lambda r: relief_at(r.lon, r.lat), st.itertuples()))
    st = pd.concat([st.reset_index(drop=True), pd.DataFrame(rel)], axis=1)
    st.to_csv(out / "amedas_stations.csv", index=False)   # coordinates: artifact only


def cmd_summary(out: Path) -> None:
    lines = ["# Kyushu high-precision fog: inventory", ""]
    if (out / "msm.csv").exists():
        m = pd.read_csv(out / "msm.csv")
        lines += ["## MSM (RISH archive)", "", m.to_markdown(index=False), ""]
    if (out / "himawari.csv").exists():
        h = pd.read_csv(out / "himawari.csv")
        lines += ["## Himawari (NOAA AWS, 03 UTC)", "", h.to_markdown(index=False), ""]
    if (out / "amedas_stations.csv").exists():
        a = pd.read_csv(out / "amedas_stations.csv", dtype={"block_no": str})
        a["rise5"] = a.elev - a.dem_min5
        a["contact"] = a.rise5 >= 300
        rc = sorted(c for c in a if c.startswith("rh_"))      # chronological; last = latest check day
        a["rh_now"] = a[rc[-1]] >= 20
        a["rh_since_2021"] = (a[[c for c in rc if c >= "rh_2021"]] >= 20).all(axis=1)
        a["rh_first"] = a[rc].ge(20).idxmax(axis=1).str[3:7].where(a[rc].ge(20).any(axis=1))
        pub = a.drop(columns=["lat", "lon", "prec_no"])
        pub.to_csv(out / "amedas_inventory.csv", index=False)
        hum = a[a.rh_now]
        lines += ["## Stations with hourly humidity (2024-07-15 ≥ 20 h)", "",
                  f"Active stations {len(a)}; with humidity {len(hum)} (since 2021: {int(a.rh_since_2021.sum())}); "
                  f"humidity & elevation ≥ 500 m {int((hum.elev >= 500).sum())}; humidity & contact (≥ 300 m above 5 km min) "
                  f"{int(hum.contact.sum())}; first check year with humidity {hum.rh_first.value_counts().sort_index().to_dict()}", "",
                  "|Kind|Block|Name|Elev m|Rise 5 km m|Contact|RH by check day|", "|---|---|---|---:|---:|---|---|"]
        for r in hum.sort_values("elev", ascending=False).itertuples():
            lines.append(f"|{r.kind}|{r.block_no}|{r.name}|{r.elev:.0f}|{r.rise5:.0f}|{'yes' if r.contact else ''}|"
                         + " ".join(str(int(getattr(r, c))) for c in rc) + "|")
        lines.append("")
    (out / "README.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["msm", "himawari", "amedas", "summary"])
    p.add_argument("--out", type=Path, default=Path("out"))
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    dict(msm=cmd_msm, himawari=cmd_himawari, amedas=cmd_amedas, summary=cmd_summary)[a.cmd](a.out)


if __name__ == "__main__":
    main()
