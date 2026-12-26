from pathlib import Path
import sys,numpy as np,pandas as pd
def sites():
    q=np.load("p/px.npz")
    i,j=q["i"].astype(int),q["j"].astype(int)
    k=np.where((i%6==2)&(j%6==2))[0]
    return pd.DataFrame(dict(px=k,i=i[k]//6,j=j[k]//6,station=["p"+str(a) for a in k])),len(i)
def sat(month):
    s,n=sites(); path=Path("raw")
    m=np.load(path/f"m_{month}.npz")
    a=np.zeros((len(m["t"]),len(s)),np.uint8);h=a.copy()
    for num,ix in enumerate(np.array_split(np.arange(n),10)):
        k=np.flatnonzero(s.px.between(ix[0],ix[-1]))
        sel=s.px.to_numpy()[k]-ix[0]
        with np.load(path/f"c{num}_{month}.npz") as f:
            a[:,k]=f["a"][:,sel];h[:,k]=np.unpackbits(f["h"],axis=1)[:,sel]
    take=m["s"]==9
    print("excluded H8",int((~take).sum()))
    np.savez_compressed(f"result/sat_{month}.npz",a=a[take],h=h[take],t=m["t"][take],station=s.station.to_numpy(str))
    if month=="2024-05":s.to_csv("result/grid.csv",index=False)
    print(month,a.shape,h.mean())

Path("result").mkdir(exist_ok=True)
sat(sys.argv[2])
