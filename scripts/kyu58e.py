from pathlib import Path
import pandas as pd,numpy as np
from scipy.special import expit
import realfog_fit2 as f
out=Path('out');out.mkdir(exist_ok=True)
g=pd.read_csv("docs/kyu55/pixels.csv")[["pixel","site","i","j"]]

parts=[]
for path in sorted(Path('era').rglob('box_*.npz')):
    with np.load(path) as x:
        la,lo=x['la'],x['lo']
        dt=pd.DatetimeIndex(pd.to_datetime(x['t'].astype(str)))
        use=dt.year.isin([2007,2008,2009,2014])&(dt.month>=5)&(dt.month<=10)&(dt.hour<=6)
        if not use.any():continue
        parts.append({**{k:x[k][use] for k in x.files if k.startswith('e_')},'t':dt[use].to_numpy()})
order=np.argsort(np.concatenate([q['t'] for q in parts]))
weather={k:np.concatenate([q[k] for q in parts])[order] for k in parts[0]}
del parts
time=pd.DatetimeIndex(weather.pop('t'))
assert np.array_equal(time.hour,np.tile([0,3,6],len(time)//3)) and time.is_unique
print('DATA monthly',pd.Series(time.year).groupby([time.year,time.month]).size().to_dict())
assert all(set(time[time.year==y].month)==set(range(5,11)) for y in set(time.year))
print('DATA weather',len(time))

assert set(time.year)=={2007,2008,2009,2014}
pd.Series(time).to_csv(out/'times.csv',index=False)

for k,r in g.iterrows():
    y=np.argmin(abs(la-(46-(r.i+.5)*.005)))
    x=np.argmin(abs(lo-(122+(r.j+.5)*.005)))
    col={a:v[...,y,x] for a,v in weather.items()}
    F=f.era({a:v[:,None,...] for a,v in col.items()},np.arange(0,2601,5)[None,:])
    for name in ['rh','cbz','lclz']:
        assert np.isfinite(F[name]).all()
    contact=expit((F['rh']-90)/4)*expit(-F['cbz']*5)
    np.save(out/f"e{r.pixel}.npy",contact.mean(0))
