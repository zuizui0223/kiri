import pandas as pd,numpy as np,subprocess,io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import xml.etree.ElementTree as ET
out=Path('out');out.mkdir(exist_ok=True)
base="https://noaa-global-hourly-pds.s3.amazonaws.com/"
old={47520,47574,47597,47617,47618,47620,47637,47640,47649,47684,47690}
def dl(url):
    return subprocess.check_output(["curl","-fsSL","--retry","3","--max-time","60",url])
def listing(y):
    files=ET.fromstring(dl(base+f"?list-type=2&prefix={y}/47"))
    assert files.findtext("{*}IsTruncated")=="false"
    return {int(n.text[5:10]) for n in files.findall(".//{*}Key") if n.text.endswith("099999.csv") and 47400<=int(n.text[5:10])<47900}
def read(s):
    rows=[]
    for y in (2008,2013):
        a=pd.read_csv(io.BytesIO(dl(base+f"{y}/{s}099999.csv")),low_memory=False)
        a=a[a.REPORT_TYPE.eq("FM-12")&a.DATE.str[11:].isin(["00:00:00","06:00:00"])]
        if len(a)<500 or "VIS" not in a or a.DATE.duplicated().any():return
        rows.append(a.reindex(columns="DATE NAME LONGITUDE LATITUDE ELEVATION VIS AW1 MW1".split()))
    a=pd.concat(rows,ignore_index=True)
    x,y=a.LONGITUDE.median(),a.LATITUDE.median()
    if a.LATITUDE.max()-a.LATITUDE.min()>.03 or a.LONGITUDE.max()-a.LONGITUDE.min()>.03:return
    region=("Hokkaido" if 47400<=s<47500 and y>41 else "Tohoku" if 47500<=s<47600 and 36.8<y<41.6 else "Shikoku" if 132<x<134.95 and 32.65<y<34.38 and s>=47800 else "Chubu" if 135.5<x<139.1 and 34.5<y<38.6 and s<47800 else None)
    if not region:return
    print(s,region,a.NAME.iloc[0],x,y,a.AW1.count(),a.MW1.count(),flush=True)
    a["station"]=s;a["region"]=region
    return a
stations=sorted((listing(2008)&listing(2013))-old)
with ThreadPoolExecutor(5) as pool:
    data=pd.concat([a for a in pool.map(read,stations) if a is not None])
data.to_csv(out/"obs.csv",index=False)
data.groupby(["region","station","NAME"])[["LATITUDE","LONGITUDE","ELEVATION"]].median().to_csv(out/"locations.csv")
