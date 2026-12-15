"""Influence and conservative date exclusion on the new geography."""
import json
from pathlib import Path
import pandas as pd
from scripts.fog_smooth import evaluate

def main():
    out=Path("audit")
    out.mkdir(exist_ok=True)
    d=pd.read_csv("input/external.csv.gz",dtype={"STATION":str},float_precision="round_trip")
    s=pd.read_csv("source/surface_route_pairs.csv.gz",usecols=["slot"])
    days=pd.to_datetime(s.slot,utc=True).dt.strftime("%Y-%m-%d")
    loc=pd.read_csv("global/surface_route_pairs.csv.gz",dtype={"STATION":str})
    models=["physical","stack_contact","hard","smooth100"]
    ids=d.loc[d.era5_lowest_height_offset_m < -500,"STATION"].unique()
    g=d[d.STATION.isin(ids)]
    stats={}
    for sid,z in g.groupby("STATION"):
        row=loc[loc.STATION==sid].iloc[0]
        stats[sid]=dict(height=float(row.ELEVATION),lat=float(row.LATITUDE),lon=float(row.LONGITUDE),
            offset=float(z.era5_lowest_height_offset_m.mean()),n=len(z),events=int(z.fog.sum()),
            averages=z[models].mean().to_dict(),brier=z[models].sub(z.fog,axis=0).pow(2).mean().to_dict())
    for name,q in [("no_site",d[~d.STATION.isin(ids)]),("no_dates",d[~d.day.isin(days)])]:
        r=evaluate(q,models)
        r.update(sites=q.STATION.nunique(),hard_sites=q.loc[q.era5_lowest_height_offset_m < -500,"STATION"].nunique(),
                 transition_sites=q.loc[q.era5_lowest_height_offset_m.between(-720,-280),"STATION"].nunique(),
                 influence=stats)
        print("RESULT",name,json.dumps(r,allow_nan=False,separators=(",",":")))
        (out/(name+".json")).write_text(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
