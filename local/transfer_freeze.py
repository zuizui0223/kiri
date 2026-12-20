import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import rasterio,subprocess
from concurrent.futures import ThreadPoolExecutor
out=Path("out");out.mkdir(exist_ok=True)
old=pd.read_csv("prior/all.csv")
weights=[]
for year in [2008,2013]:
    for left in sorted(old.station.unique()):
        g=old[(old.station!=left)&(old.year!=year)&old.symbol.isin([0,1,2])]
        t=old[(old.station==left)&(old.year==year)]
        for k in ["lee","horizontal"]:
            cols=["raw","opt_"+k,"rain_opt"]
            sc=StandardScaler().fit(g[cols])
            m=LogisticRegression(C=.1,max_iter=500).fit(sc.transform(g[cols]),g.symbol)
            assert list(m.classes_)==[0,1,2]
            error=np.abs(t[k]-m.predict_proba(sc.transform(t[cols]))[:,2]).max()
            assert error<1e-4,error
            beta=m.coef_/sc.scale_
            for i in range(3):
                weights.append([year,left,k,i,m.intercept_[i]-beta[i]@sc.mean_,*beta[i],error])
pd.DataFrame(weights,columns="year left model state intercept raw opt rain replay_error".split()).to_csv(out/"weights.csv",index=False)
loc=pd.read_csv("obs/locations.csv")
# Remove Kanto and Kinki inclusions in the bounding box, and Fuji with no visibility.
loc=loc[~loc.station.isin([47624,47641,47651,47759,47761,47772,47780,47639])].copy()
assert not set(loc.station)&{47520,47574,47597,47617,47618,47620,47637,47640,47649,47684,47690,47818,47821,47814,47824,47829}
def download(pair):
    i,j=pair
    name=f"Copernicus_DSM_COG_30_N{i:02d}_00_E{j:03d}_00_DEM"
    dest=name+".tif"
    url=f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{dest}"
    code=subprocess.check_output(["curl","-sSL","--retry","4","-w","%{http_code}",url,"-o",dest]).decode()
    if code=="404":
        print("no tile",pair)
        return
    assert code=="200",(code,pair)
    with rasterio.open(dest) as src:
        np.savez_compressed(out/f"tile{i}_{j}.npz",data=src.read(1),inv=list(~src.transform))
tiles={(int(y+dy),int(x+dx)) for y,x in loc[["LATITUDE","LONGITUDE"]].values for dx in [-.132,0,.132] for dy in [-.092,0,.092]}
with ThreadPoolExecutor(5) as pool:list(pool.map(download,sorted(tiles)))
assert all((out/f"tile{int(y)}_{int(x)}.npz").exists() for y,x in loc[["LATITUDE","LONGITUDE"]].values)
loc.to_csv(out/"sites.csv",index=False)
print(loc.groupby("region").size())