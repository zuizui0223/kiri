from paired_goes import df,pd,Path
import numpy as np
import warnings,sys
from scipy.special import ndtr
rows=[];manifest=[]
sample='--partial' in sys.argv
for slot,d in df.groupby('slot'):
 t=pd.Timestamp(slot);name=t.strftime('%Y%j%H')
 out=d[['STATION','slot','z','base10','top10','dz']].copy()
 for field in ['ACHAC','CMIPC','skin','temperature']:
    path=Path('thermal/'+field+name+'.npz')
    if not path.exists():continue
    with np.load(path) as f:
        assert np.array_equal(f['s'],d.STATION)
        v=f['v']
        start=end=t
        if 'q' in f:
            start=pd.Timestamp(f['start'].item().decode())
            end=pd.Timestamp(f['end'].item().decode())
            assert t<start<end<t+pd.Timedelta(minutes=5)
            v[f['q']!=0]=np.nan
            if field=='CMIPC':
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning)
                    out['bt']=np.nanmedian(v[:,1:4,1:4],axis=(1,2))
                    out['texture']=np.nanstd(v,axis=(1,2))
            else:out['cth']=v[:,2,2]
        elif field=='skin':out['skin']=v
        else:
            # approximate model-level heights relative to ERA terrain, not station
            assert v.shape[1]==11
            heights=np.array([10,30,52,75,101,129,160,194,230,270,314])
            index=v.argmax(1)
            out['inv']=v.max(1)-v[:,0]
            out['invz']=np.where(index>0,heights[index],0)
            out['cap']=out.inv*(index==10)
            out['above']=out.inv*((out.invz-out.dz)>0)
        manifest.append([slot,field,start,end,str(f['key']),str(f['sha'])])
 rows.append(out)
a=pd.concat(rows)
for key in ['cth','bt','texture','skin','inv','invz','cap','above']:
 if key not in a:a[key]=np.nan
a['contrast']=a.skin-a.bt
a['topgap']=a.cth-a.z
a['basegap']=a.topgap-(a.top10-a.base10)
a['overlap']=ndtr(-a.basegap/300)*ndtr(a.topgap/300)
a['warm']=np.exp(-.5*(a.contrast/5)**2)
a['warmcontact']=a.warm*a.overlap
a['low']=np.exp(-.5*(a.topgap/1000)**2)
a['has_top']=a.cth.notna().astype(float)
a['has_layer']=a.basegap.notna().astype(float)
a['has_ir']=a.contrast.notna().astype(float)
print(len(manifest),a.count())
if not sample:assert len(manifest)==189*4
a.drop(columns=['z','base10','top10','dz']).to_csv('ir_input.csv.gz',index=False)
pd.DataFrame(manifest,columns='slot field start end key sha256'.split()).to_csv('ir_manifest.csv',index=False)
