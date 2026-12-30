"""LOMO, matched satellite and MSM slopes. Never fit a held-out mountain."""
import numpy as np,pandas as pd
from pathlib import Path
from scipy.special import expit,logit
import realfog10 as sat, realfog9 as r, cloudline as c
from sklearn.metrics import roc_auc_score
out=Path('report')
out.mkdir(exist_ok=True)
D=pd.read_pickle('r9/train.pkl')
P=pd.read_pickle('sf/sat.pkl')
D=D[D.cam.isin([58,59,60,68]) & D.t0.dt.hour.isin([9,12,15])].copy()
M=sat.attach(D,P)
assert not M.duplicated(['cam','t','pid']).any()
M['contact']=expit(-M.base/.2)
M['local']=M.e3-M.e15
M['touch']=M.contact*M.e3
M['wetcloud']=M.rh*M.e3
M['touch_local']=M.local*M.contact
M['obscured']=M.ice*M.low*M.contact
M['overlap']=M.contact*(1-M.notop)*expit(M.top/.15)
combined=list(dict.fromkeys(r.XB+sat.SATF))
extra=['contact','local','touch','wetcloud','touch_local','obscured','overlap']
assert np.isfinite(M[combined+extra+['D','seen']]).all().all()
assert set(M.cam)=={58,59,60,68}
print('DATA',M.groupby('cam').t.nunique().to_dict())
for model,features in [('joint',combined+extra)]:
    M[model]=np.nan
    for n in sorted(M.cam.unique()):
        train=M[M.cam!=n]
        mask=M.cam==n
        assert n not in set(train.cam)
        M.loc[mask,model]=sat.fit(train,features)(M[mask])
    assert M[model].between(0,1).all()
    print('FIT',model,flush=True)

from PIL import Image
from glob import glob
from collections import Counter
from cloudline import G1,POS,POSE
# Same camera ray tracing as cloudline.elevation, extended to compute terrain derivatives.
def derivatives(no, W, H):
    """Elevation (m) and distance (m) of the terrain in every pixel of a photograph W x H."""
    import math
    from scipy.ndimage import map_coordinates
    d = np.load(G1(f"**/dem{no}.npz")); Z = np.where(d["z"] == -9999, 0, d["z"] / 10.).astype(float); x0, y0 = int(d["x0"]) * 256, int(d["y0"]) * 256; la0, lo0 = POS[no]; Q = 2 ** 14 * 256; R = np.concatenate([np.arange(120, 3000, 10.), np.arange(3000, 9000, 15.), np.arange(9000, 14000, 40.)])
    def at(E, N): la = la0 + N / 111200; lo = lo0 + E / (111320 * math.cos(math.radians(la0))); return map_coordinates(Z, [(1 - np.arcsinh(np.tan(np.radians(la))) / np.pi) / 2 * Q - y0 - .5, (lo + 180) / 360 * Q - x0 - .5], order=1, mode="constant", cval=0)
    de, dn, yaw, pit, rol, f = POSE[no]; az = np.arange(yaw - 60, yaw + 60, .04); zc = float(at(np.array([de]), np.array([dn]))[0]) + 6; a = np.radians(az)[:, None]; zz = at(de + R * np.sin(a), dn + R * np.cos(a)); cum = np.maximum.accumulate(np.degrees(np.arctan2(zz - zc - R ** 2 / (2 * 6371000) * .87, R)), 1)
    x, y = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5); u, v = (x - W / 2) / W, -(y - H / 2) / W; c, s = math.cos(math.radians(rol)), math.sin(math.radians(rol)); u, v = c * u - s * v, s * u + c * v; cp, sp = math.cos(math.radians(pit)), math.sin(math.radians(pit)); Y, V = f * cp - v * sp, f * sp + v * cp; A = np.degrees(np.arctan2(u, Y)) + yaw; E = np.degrees(np.arctan2(V, np.hypot(u, Y))); i = np.clip(np.round((A - az[0]) / .04).astype(int), 0, len(az) - 1); k = np.empty(i.shape, int)
    for q in np.unique(i): m = i == q; k[m] = np.searchsorted(cum[q], E[m])
    ok = k < len(R); k = np.minimum(k, len(R) - 1)
    east=de+R[k]*np.sin(a[i,0])
    north=dn+R[k]*np.cos(a[i,0])
    return (at(east+100,north)-at(east-100,north))/200,(at(east,north+100)-at(east,north-100))/200

S=pd.concat([pd.read_pickle(p) for p in Path('ms').rglob('*.pkl')])
S=S[S.k==0].assign(cam=lambda g:g.no,t0=lambda g:g.t+pd.Timedelta('9h'))
L=pd.read_csv('layers/layers.csv',parse_dates=['t0'])
X=M[(M.t0.dt.hour==15)&M.t0.dt.month.between(5,10)].copy()
print('DATA before',X.groupby('cam').t.nunique().to_dict())
X=X.merge(S[['cam','t0','wind_direction_10m']],on=['cam','t0'],how='left',validate='m:1').merge(L,on=['cam','t0'],validate='m:1',how='left')
rows=[]
audit=[]
for n,g in X.groupby('cam'):
    H=Counter(Image.open(p).height for p in glob(f'terrain/lab/{n}_*.jpg')).most_common(1)[0][0]
    lab,_=c.patches(n,960,H)
    gx,gy=derivatives(n,960,H)
    u=g.copy()
    for key,v in [('gx',gx),('gy',gy)]:
        u[key]=u.pid.map({pid:np.nanmedian(v[lab==pid]) for pid in u.pid.unique()})
    assert np.isfinite(u[['gx','gy']]).all().all(),(n,H,u.pid[u.gx.isna()].unique())
    a=np.deg2rad(u.wind_direction_10m)
    lift=-u.wind_speed_10m*(u.gx*np.sin(a)+u.gy*np.cos(a))
    base=u.lower.fillna(u.h+1000*u.base)
    u['windterm']=(.05*np.tanh(lift)*np.exp(-.5*((u.h-base)/200)**2)).fillna(0)
    p=u.groupby('pid').agg(h=('h','first'),seen=('seen','mean'),D=('D','mean'),w=('windterm','mean'),count=('t','size'))
    assert p.index.size>=4
    avg=lambda x:np.average(x,weights=p['count'])
    shift=u.joint.mean()-avg(p.D)
    p['mean_only']=p.D+shift
    assert p.mean_only.between(0,1).all()
    # Project out both equal-patch and count-weighted means within each band.
    def center(q):
        A=np.column_stack([np.ones(len(q)),q['count'].to_numpy(float)])
        return q.w-A@np.linalg.lstsq(A,q.w,rcond=None)[0]
    d=pd.concat([center(q) for _,q in p.groupby('h')]).reindex(p.index)
    for name,delta in [('strict',d),('flex',p.w-avg(p.w))]:
        b=p.mean_only
        scale=min(1.,*((1-b[delta>0])/delta[delta>0]).tolist(),*(-b[delta<0]/delta[delta<0]).tolist())
        p[name]=b+scale*delta
        assert abs(avg(p[name])-u.joint.mean())<1e-10
        assert p[name].between(-1e-10,1+1e-10).all()
    drift=(p.strict-p.D-shift).groupby(p.h).mean().abs().max()
    assert drift<1e-10
    audit.append(dict(site=r.NAME[n],times=u.t.nunique(),patches=len(p),wind_times=u[u.wind_direction_10m.notna()].t.nunique(),layer_times=u[u.lower.notna()].t.nunique(),shift_pp=100*shift,drift=drift,strict_adjust_pp=100*d.abs().mean(),target=100*u.joint.mean()))
    p['pid']=p.index
    p.assign(site=r.NAME[n]).to_csv(out/f'patch_{n}.csv',index=False)
    for k in ['seen','D','mean_only','strict','flex']:
        z=c.shape(p.reset_index(drop=True).assign(hid=p.seen.values,fog=p[k].values))
        rows.append(dict(site=r.NAME[n],model=k,freq=100*avg(p[k]),gap=z['fog_top']-z['fog_mid'],patch=100*(p[k]-p.seen).abs().mean(),band=100*(p[k]-p.seen).groupby(p.h).mean().abs().mean()))
pd.DataFrame(audit).to_csv(out/'audit.csv',index=False)
R=pd.DataFrame(rows).set_index('site')
R.to_csv(out/'sites.csv')
K=['freq','gap','patch','band']
E=pd.concat([(R[R.model==k][K]-R[R.model=='seen'][K]).abs().assign(model=k) for k in ['D','mean_only','strict','flex']])
E.to_csv(out/'errors.csv')
A=E.groupby('model')[K].mean()
print('RESULT',A)
A.to_csv(out/'means.csv')
import itertools
idx=np.array(list(itertools.product(range(4),repeat=4)))
for k in ['strict','flex']:
    gain=E[E.model=='D'][K]-E[E.model==k][K]
    gain.to_csv(out/f'gain_{k}.csv')
    pd.DataFrame(np.quantile(gain.to_numpy()[idx].mean(axis=1),[.025,.975],axis=0),columns=K).to_csv(out/f'interval_{k}.csv')
    print('RESULT',k,((gain.freq>1e-8)&(gain.gap>1e-8)).sum())
    if k=='strict':assert gain.gap.abs().max()<1e-8
