"""Mountain fog truth package: one tidy station table plus the annual JMA fog days (public station metadata)."""
from pathlib import Path
import numpy as np
import pandas as pd

inv, out = Path("inv"), Path("pkg")
out.mkdir(exist_ok=True)
rel = pd.read_csv(inv / "relief.csv", dtype={"key": str})
r = lambda src: rel[rel.src == src].set_index("key")  # noqa: E731

jst = pd.read_csv(inv / "jma/jma_stations.csv")
jin = pd.read_csv(inv / "summary/jma_inventory.csv")
j = jst.merge(jin[["block_no", "years", "first", "last", "fog_days_mean", "mountain", "usable"]], on="block_no", how="left")
rj = r("jma")
j = j.assign(station_id="JMA" + j.block_no.astype(str), source="JMA ETRN (visual fog days)", country="JP",
             dem_min5_m=j.block_no.astype(str).map(rj.dem_min5), dem_max5_m=j.block_no.astype(str).map(rj.dem_max5))
j = j.rename(columns={"elev": "elev_m", "years": "jma_fog_years_1991_2020", "first": "jma_first_year",
                      "last": "jma_last_year", "fog_days_mean": "jma_fog_days_per_year", "usable": "usable_climatology"})

ist = pd.read_csv(inv / "isd/isd_stations.csv", dtype={"sid": str})
iin = pd.read_csv(inv / "summary/isd_inventory.csv", dtype={"sid": str})
i = ist.merge(iin[["sid", "vis_years_a1", "rh_years", "vis", "fog", "fog_pct", "rh98_pct", "usable_vis_a1", "usable_rh"]],
              on="sid", how="left")
ri = r("isd")
i = i.assign(station_id="NOAA" + i.sid, source="NOAA NCEI Global Hourly", country=np.where(i.ctry == "TW", "TW", "JP"),
             dem_min5_m=i.sid.map(ri.dem_min5), dem_max5_m=i.sid.map(ri.dem_max5))
i = i.rename(columns={"elev": "elev_m", "vis_years_a1": "hourly_years_2016_2024", "vis": "hourly_vis_hours",
                      "fog": "hourly_fog_hours", "fog_pct": "hourly_fog_pct", "rh98_pct": "hourly_rh98_pct",
                      "usable_vis_a1": "usable_hourly_fog", "usable_rh": "usable_hourly_rh"})

cst = pd.read_csv(inv / "codis/codis_stations.csv", dtype={"sid": str})
cin = pd.read_csv(inv / "summary/codis_inventory.csv", dtype={"sid": str})
c = cst.merge(cin[["sid", "vis_years", "rh_years", "vis", "fog", "fog_pct", "rh98_pct", "usable"]], on="sid", how="left")
rc = r("codis")
c = c.assign(station_id="CWA" + c.USAF.astype(str), source="CWA CODiS hourly (fog = vis < 1 km, RH >= 95 %, no rain)",
             country="TW", dem_min5_m=c.sid.map(rc.dem_min5), dem_max5_m=c.sid.map(rc.dem_max5), usable_hourly_rh=c.usable)
c = c.rename(columns={"elev": "elev_m", "vis_years": "hourly_years_2016_2024", "vis": "hourly_vis_hours",
                      "fog": "hourly_fog_hours", "fog_pct": "hourly_fog_pct", "rh98_pct": "hourly_rh98_pct",
                      "usable": "usable_hourly_fog"})

cols = ["station_id", "source", "name", "country", "lat", "lon", "elev_m", "dem_min5_m", "dem_max5_m",
        "jma_fog_years_1991_2020", "jma_first_year", "jma_last_year", "jma_fog_days_per_year", "usable_climatology",
        "hourly_years_2016_2024", "hourly_vis_hours", "hourly_fog_hours", "hourly_fog_pct", "hourly_rh98_pct",
        "usable_hourly_fog", "usable_hourly_rh"]
t = pd.concat([d.reindex(columns=cols) for d in (j, i, c)], ignore_index=True)
t["rise5_m"] = t.elev_m - t.dem_min5_m
t["mountain"] = (t.elev_m >= 500) | (t.rise5_m >= 300)
t["contact_site"] = t.rise5_m >= 300
t.to_csv(out / "kiri_mountain_fog_truth_stations_v1.csv", index=False)
fd = pd.read_csv(inv / "jma/jma_fogdays.csv")
fd.assign(station_id="JMA" + fd.block_no.astype(str)).drop(columns=["block_no"]).to_csv(
    out / "kiri_jma_annual_fog_days_v1.csv", index=False)
for name in ("isd/isd_years.csv", "codis/codis_years.csv"):
    p = inv / name
    if p.exists():
        pd.read_csv(p, dtype={"sid": str}).to_csv(out / f"kiri_{Path(name).stem}_v1.csv", index=False)
print(t.groupby("source").agg(n=("station_id", "size"), mountain=("mountain", "sum"), contact=("contact_site", "sum")).to_string())
print("usable climatology", int(t.usable_climatology.fillna(False).sum()), "usable hourly fog",
      int(t.usable_hourly_fog.fillna(False).sum()), "usable hourly RH", int(t.usable_hourly_rh.fillna(False).sum()))
