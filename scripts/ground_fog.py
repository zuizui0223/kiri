import scripts.global_visibility as gv
from scripts.global_visibility import *
h=pd.read_csv(io.BytesIO(get(session(),HISTORY).content),dtype=str)
h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
for c in ["LAT","LON","BEGIN","END"]:h[c]=pd.to_numeric(h[c],errors="coerce")
boxes=[(34,36,-84,-82),(37,39,-81,-79),(40,42,-79,-77),(43,45,-73,-71)]
jobs=[]
for i,(s,n,w,e) in enumerate(boxes):
    q=h[h.LAT.between(s,n)&h.LON.between(w,e)&(h.BEGIN<=20241231)&(h.END>=20230101)]
    jobs.extend((k,i) for k in q.id.unique())
def fetch(job):
    k,i=job
    try:return process((f"{gv.YEAR}/{k}.csv",i))[0]
    except Exception as ex:print("SKIP",k,str(ex)[:130],flush=True)
out=pathlib.Path("out")
out.mkdir(exist_ok=True)
for year in [2023,2024]:
    gv.YEAR=year
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        d=pd.concat(list(pool.map(fetch,jobs)),ignore_index=True)
    print("OBS",year,len(jobs),d.STATION.nunique(),len(d),d.fog.sum(),(d.visibility_m<1000).sum(),flush=True)
    print(d.groupby("sampling_stratum").fog.agg(["size","count","sum"]),flush=True)
    d.to_csv(out/f"{year}.csv.gz",index=False)
