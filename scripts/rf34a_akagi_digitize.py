"""Extract Akagi 2009-2016 published Fig 3/4 vector coordinates without fitting.
Figure 3: annual series monthly rates (one missing May).
Figure 4: mean observed fog hours for each hour of day (not frequencies).
"""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd

def digitize(path):
    d=json.loads(Path(path).read_text());p=d[2]["rect"];x0,yt,x1,y0=p
    assert 320<x0<322 and 371<yt<373 and 497<x1<499 and 511<y0<513
    step=(x1-x0)/7
    series=[]
    for obj in d:
        x,y,xx,yy=obj["rect"];items=obj["items"]
        if obj["type"]=="s" and 332<x<360 and 370<y<512 and 484<xx<486 and len(items) in [5,6] and all(i[0]=="l" for i in items):
            pts=np.array([items[0][1]]+[i[2] for i in items])
            assert all(np.allclose(items[i][2],items[i+1][1],atol=.01) for i in range(len(items)-1))
            month=5+np.round((pts[:,0]-(x0+step/2))/step).astype(int)
            assert np.array_equal(month,np.arange(month[0],12)) and 5<=month[0]<=6
            assert np.max(abs(pts[:,0]-(x0+(month-4.5)*step)))<.15
            vals=.30*(y0-pts[:,1])/(y0-yt)
            assert np.all((vals>=0)&(vals<=.3))
            series.append((month,vals))
    assert len(series)==8
    out=[]
    # Plot vector objects follow the exact 2009..2016 legend marker order.
    for y,(m,v) in enumerate(series,2009):
        for mm,vv in zip(m,v):out.append(dict(year=y,month=mm,observed=vv))
    M=pd.DataFrame(out);assert len(M)==55 and M[(M.year==2014)&(M.month==5)].empty
    q=d[116]["rect"];x0,yt,x1,y0=q
    assert 331<x0<333 and 563<yt<565 and 682<y0<684
    bars=d[117]["items"];assert len(bars)==24 and all(i[0]=="re" for i in bars)
    step=(x1-x0)/24;rows=[]
    for _,(x,y,xx,yy),_ in bars:
        hour=int(round(((x+xx)/2-(x0+step/2))/step))
        assert abs(yy-y0)<.02 and 0<=hour<24
        rows.append(dict(hour=hour,observed_hours=50*(y0-y)/(y0-yt)))
    H=pd.DataFrame(rows).sort_values("hour");assert H.hour.nunique()==24
    assert H.observed_hours.between(0,50).all()
    return M,H

if __name__=="__main__":
    M,H=digitize(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
    M.to_csv(out/"akagi_month_observed.csv",index=False,float_format="%.8f")
    H.to_csv(out/"akagi_hour_observed.csv",index=False,float_format="%.8f")
    print(M.pivot(index="year",columns="month",values="observed").mul(100).round(2).to_string())
    print("hour sum",H.observed_hours.sum())
