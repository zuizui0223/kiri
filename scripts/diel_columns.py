"""Solar strata at fixed locations. Run after fixed_columns.py."""
from pathlib import Path
import numpy as np
from fixed_columns import write
import hashlib,json

def build():
 out=Path('diel');out.mkdir(exist_ok=True)
 rows=[];checks=[];profiles=[]
 for t in ['N30E130','N38E138']:
  p=Path('cloud')/t
  z=np.load(p/'summary.npz')
  hashes=json.loads((p/'manifest.json').read_text())['metadata']['diel_aggregation']['input_hashes']['monthly_accumulators']
  a=np.load('columns/'+t+'.npz')
  x=a['longitude']*4;y=(90+a['latitude'])*4
  u=x%1;v=y%1
  w=np.stack([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v],axis=1)
  ids=(np.floor(y)*1440+np.floor(x)).astype(int)[:,None]+[0,1,1440,1441]
  h=a['altitude_m'];area=a['area_weight'];r=a['row'];c=a['col']
  num=den=0;error=0;allcf=[];shares=[]
  for month,days in enumerate([31,28,31,30,31,30,31,31,30,31,30,31],1):
   file,=Path('inputs/monthly/month_%02d'%month).glob('*.npz')
   assert hashlib.sha256(file.read_bytes()).hexdigest()==hashes[str(month)]
   d=dict(np.load(file));idx=np.argsort(d['ids']);i=idx[np.searchsorted(d['ids'][idx],ids)]
   assert np.array_equal(d['ids'][i],ids)
   off=np.r_[0,np.cumsum(d['hi']-d['lo']+1)]
   def lookup(levels):
    k=levels-d['lo'][i][...,None]
    assert (k>=0).all() and (k<=(d['hi'][i]-d['lo'][i])[...,None]).all()
    j=off[i][...,None]+k
    assert not d['n_below'][:,j].any() and not d['n_above'][:,j].any()
    return (w[None,:,:,None]*d['s_all'][:,j]).sum(2)
   n=d['n_all'][:,i]
   assert (n.sum(0)==320).all()
   counts=(w*n).sum(2)
   assert (counts>0).all()
   S=lookup((h+100)//50)
   cf=S/counts[:,:,None]
   pooled=S.sum(0)/320
   error=max(error,abs(pooled-a['cf'][month-1]).max())
   allcf.append(cf);shares.append(counts/320)
   ix=(a['dsm_m']+100)/50;l=ix.astype(int)
   land=lookup(l[:,None,None]+np.arange(2))
   num=num+days*(land[:,:,0]+(ix-l)*(land[:,:,1]-land[:,:,0]))
   den=den+days*counts
   for name,arr in zip(['day','night','equal','pooled'],[cf[0],cf[1],cf.mean(0),pooled]):
    avg=np.average(arr,axis=0,weights=area);k=avg.argmax()
    delta=arr[:,h==1550]-arr[:,h==750] if t=='N30E130' else None
    rows.append(dict(tile=t,month=month,stratum=name,peak_m=h[k],upper=int(k==len(h)-1),peak_cf=avg[k],delta_pp='' if delta is None else 100*np.average(delta.ravel(),weights=area),day_share=np.average(counts[0]/320,weights=area)))
    profiles.extend(dict(tile=t,month=month,stratum=name,altitude_m=level,cf=value) for level,value in zip(h,avg))
  err=[abs(num[j]/den[j]-z[name+'_model_cloud_fraction'][r,c]).max() for j,name in enumerate(['day','night'])]
  print(t,error,err)
  assert max([error]+err)<1e-6 and np.isfinite([error]+err).all()
  checks.append(dict(tile=t,n=len(r),pooled_error=error,day_error=err[0],night_error=err[1]))
  np.savez_compressed(out/(t+'.npz'),cf=np.array(allcf,'f4'),sample_share=np.array(shares,'f4'),stratum=['day','night'],**{k:a[k] for k in a.files if k!='cf'})
 for name,records in [('peaks',rows),('profiles',profiles),('checks',checks)]:write(out/(name+'.csv'),records)
if __name__=='__main__':build()
