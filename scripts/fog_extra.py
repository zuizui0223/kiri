"""Additional geography for the regional-only 2024 stack."""
from pathlib import Path
import sys
import pandas as pd
from scripts.fog_tensors import vertical
from scripts.fog_wide import terrain

if __name__=="__main__":
    d=pd.read_csv("data/globaltrain/surface_route_pairs.csv.gz",dtype={"STATION":str})
    d.slot=pd.to_datetime(d.slot,utc=True)
    assert d.slot.dt.year.eq(2024).all() and not d.duplicated(["STATION","slot"]).any()
    Path("out").mkdir(exist_ok=True)
    i=int(sys.argv[1])
    if i<8:
        vertical(d,i)
    else:
        terrain(d,i-8)
