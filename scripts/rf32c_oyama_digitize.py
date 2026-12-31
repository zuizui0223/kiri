"""Digitize independent Oyama visibility-meter Figure 2.3 (2019).
Reproduce from the published PDF page 53 rendered with PyMuPDF Matrix(2,2).
Grey categories 'foggy' and 'foggy and rainy'; blue rain-only excluded.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from PIL import Image

def digitize(p):
    im=np.asarray(Image.open(p).convert("RGB"))
    assert im.shape[:2]==(1684,1191),im.shape
    frames=[(402,790,159,405),(401,789,470,716),(402,791,784,1030),(406,794,1097,1343)]
    records=[]
    for quarter,(x0,x1,y0,y1) in enumerate(frames,1):
        for hour in range(25): # last bar is printed quarter mean
            xx=x0+(hour+.5)*(x1-x0)/25;v=[]
            for k in range(round(xx)-2,round(xx)+3):
                r=im[y0:y1+1,k,:]
                gray=(r[:,0]==r[:,1])&(r[:,1]==r[:,2])&np.isin(r[:,0],[127,191,217]);gray[:45]=False
                ids=np.flatnonzero(gray[:-2]&gray[1:-1]&gray[2:])
                if len(ids)>10:
                    top=ids.min()
                    near=np.flatnonzero(gray[max(45,top-5):top])
                    if len(near):top=max(45,top-5)+near.min()
                    v.append((y1-y0-top+.5)/(y1-y0))
            assert len(v)>=3,(quarter,hour,v)
            records.append(dict(quarter=quarter,hour=hour if hour<24 else -1,observed=float(np.median(v)),column_min=min(v),column_max=max(v),n_columns=len(v)))
    D=pd.DataFrame(records)
    H=D[D.hour>=0];A=D[D.hour==-1].set_index("quarter")
    means=H.groupby("quarter")["observed"].mean()
    assert np.max(abs(means-A.observed))<.005
    days=[90,91,92,92]
    assert abs(np.average(means,weights=days)-.35)<.005
    return D
if __name__=="__main__":
    D=digitize(sys.argv[1]);D.to_csv(sys.argv[2],index=False,float_format="%.8f")
    print(D[D.hour>=0].groupby("quarter")["observed"].mean())
    print("32 common bins; annual all 24 hourly bins",np.average(D[D.hour>=0].groupby("quarter")["observed"].mean(),weights=[90,91,92,92]))
