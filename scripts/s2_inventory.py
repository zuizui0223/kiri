"""Real Sentinel-2 L1C catalog discovery, unfiltered for cloud cover.
Inventory is not image acquisition. Some assets require requester-pays credentials.
"""
import argparse,json,pathlib,urllib.request,urllib.parse
from datetime import datetime,timedelta,timezone
ENDPOINT="https://earth-search.aws.element84.com/v1/search"
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True)
    p.add_argument("--bbox",default="138.70,36.82,138.91,37.00")
    p.add_argument("--start",default="2024-06-01T00:00:00Z");p.add_argument("--end",default="2024-06-16T00:00:00Z")
    a=p.parse_args()
    query=urllib.parse.urlencode(dict(collections="sentinel-2-l1c",bbox=a.bbox,datetime=a.start+"/"+a.end,limit=100))
    url=ENDPOINT+"?"+query; features={}; seen=set(); pages=0
    while url:
        if url in seen or pages>=100:raise RuntimeError("pagination loop or page cap")
        seen.add(url);pages+=1
        with urllib.request.urlopen(url,timeout=60) as r:j=json.load(r)
        for f in j.get("features",[]):features[f["id"]]=f
        links=[x for x in j.get("links",[]) if x.get("rel")=="next"]
        if len(links)>1:raise RuntimeError("multiple next links")
        if links and links[0].get("method","GET")!="GET":raise RuntimeError("unsupported pagination method")
        url=urllib.parse.urljoin(url,links[0]["href"]) if links else None
    if not features:raise RuntimeError("no catalog scenes")
    j={"features":list(features.values())}
    scenes=[]
    for f in sorted(j["features"],key=lambda x:(x["properties"]["datetime"],x["id"])):
        t=datetime.fromisoformat(f["properties"]["datetime"].replace("Z","+00:00"))
        nearest=(t+timedelta(minutes=5)).replace(second=0,microsecond=0)
        nearest=nearest.replace(minute=nearest.minute//10*10)
        scenes.append(dict(id=f["id"],time_utc=t.isoformat(),cloud_cover_metadata=f["properties"].get("eo:cloud_cover"),
          ahi_nominal_utc=nearest.isoformat(),nominal_offset_seconds=abs((t-nearest).total_seconds()),
          assets={k:{"href":v["href"],"type":v.get("type"),"gsd":v.get("gsd")} for k,v in f["assets"].items()}))
    out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    (out/"s2_inventory.json").write_text(json.dumps(dict(status="catalog_only_no_reflectance_download",query=query,pages=pages,scenes=scenes),indent=2))
    print(json.dumps(dict(count=len(scenes),scenes=[{k:v for k,v in s.items() if k!="assets"} for s in scenes]),indent=2))
if __name__=="__main__":main()
