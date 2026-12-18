from paired_goes import df,Path,pd
import h5py,numpy as np,pyproj,hashlib
proj=pyproj.Proj(proj='geos',lon_0=-75,h=35786023,sweep='x',ellps='GRS80')
rows=[];files=[]
for slot,d in df.groupby('slot'):
 t=pd.Timestamp(slot)
 path=Path('acmc/'+t.strftime('%Y%j%H')+'.nc')
 if not path.exists():continue
 with h5py.File(path) as f:
    start=pd.Timestamp(f.attrs['time_coverage_start'].decode())
    end=pd.Timestamp(f.attrs['time_coverage_end'].decode())
    assert 0<(start-t).total_seconds()<(end-t).total_seconds()<300
    pr=f['goes_imager_projection'].attrs
    assert pr['longitude_of_projection_origin'][0]==-75 and pr['sweep_angle_axis']==b'x' and pr['perspective_point_height'][0]==35786023
    def idx(k,val):
        a=f[k].attrs
        return np.rint((val/35786023-float(a['add_offset'][0]))/float(a['scale_factor'][0])).astype(int)
    x,y=proj(d.lon.values,d.lat.values)
    cloud=f['BCM'][:];ok=(f['DQF'][:]==0)&(cloud<=1)
    files.append([slot,start,end,path.with_suffix('.txt').read_text(),hashlib.sha256(path.read_bytes()).hexdigest()])
    for s,i,j in zip(d.STATION,idx('y',y),idx('x',x)):
        assert 12<=i<1488 and 12<=j<2488,(s,i,j)
        def mean(k):
            a=np.s_[i-k:i+k+1,j-k:j+k+1]
            return cloud[a][ok[a]].mean() if ok[a].mean()>=.5 else np.nan
        rows.append([s,slot,mean(1),mean(4),mean(12)])
a=pd.DataFrame(rows,columns='STATION slot small medium large'.split())
print(len(files),len(a),a.isna().sum())
assert len(files)==df.slot.nunique() and len(a)==len(df)
a.to_csv('paired_pixels.csv.gz',index=False)
pd.DataFrame(files,columns='slot start end key sha256'.split()).to_csv('paired_sources.csv',index=False)
