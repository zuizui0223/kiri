import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
sys.path.insert(0,"scripts")
from jp_contact import cloud
s=pd.read_csv("saturation/sites.csv")
def one(t):
    q=s.copy()
    q["utc"]=t.isoformat()+"+00:00"
    log={}
    try:
        cloud(t,q,log)
        assert q.offset_km.max()<4
        q["key"]=log["key"]
    except Exception as e:
        print(t,repr(e),flush=True)
        q["top"]=float("nan")
    return q
times=[d+pd.Timedelta(hours=h) for d in pd.date_range("2025-06-01",periods=61) for h in [0,6,18]]
part=int(sys.argv[1])
with ThreadPoolExecutor(5) as pool:
    a=pd.concat(pool.map(one,times[part::6]))
    print(a.top.describe())
    a.to_csv(f"out/ahi{part}.csv",index=False)
    assert a.top.notna().any()
