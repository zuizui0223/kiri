from layer_fetch import *
import calendar,json,zipfile
def fetch_normals(sites=sites,output='layer_normals.npy'):
 for file in Path('.').glob('17*.zip'):
    with zipfile.ZipFile(file) as z:
        for item in z.namelist():
            if item.startswith(('month_','verified_','summary_')) and '/' not in item and not Path(item).exists():z.extract(item)
 A=[]
 with open('layer_manifest.csv','w') as f:
    w=csv.writer(f);w.writerow(['month','slots','sha256'])
    for m in range(1,13):
        v=json.load(open(f'verified_{m:02}.json'))
        a=Path(f'month_{m:02}.npz')
        digest=hashlib.sha256(a.read_bytes()).hexdigest()
        print(m,v['sha256']==digest,flush=True)
        meta=json.load(open(f'summary_{m:02}.json'))
        assert digest==v['sha256'] and meta['successful']==960 and meta['complete'] and meta['years']==[1991,2020]
        w.writerow([m,960,digest])
        with np.load(a) as d:
            ids,lo,hi=(d[k] for k in ['ids','lo','hi'])
            offsets=(hi-lo+1).cumsum()-(hi-lo+1)
            if m==1:
                corners=[];weights=[]
                for x,y,z,_ in sites.values():
                    i,j=(90+y)*4,x*4
                    corners.append([a*1440+b for a in (int(i),int(i)+1) for b in (int(j),int(j)+1)])
                    weights.append([(1-abs(i-a))*(1-abs(j-b)) for a in (int(i),int(i)+1) for b in (int(j),int(j)+1)])
                weights=np.array(weights)
                idx=np.searchsorted(ids,corners)
                h=(np.array([z for x,y,z,c in sites.values()])[:,None,None]+100+np.arange(0,601,50))/50
                valid=(ids[idx]==corners)[:,:,None]&(h>=lo[idx,None])&(h<=hi[idx,None])
                mask=((weights[:,:,None]<1e-10)|valid).all(1)
                pos=np.clip(h,lo[idx,None],hi[idx,None])
                q=np.floor(pos).astype(int);frac=pos-q
                j0=offsets[idx,None]+q-lo[idx,None]
                j1=np.minimum(j0+1,(offsets+hi-lo)[idx,None])
                ref=[ids,lo,hi]
            assert all(np.array_equal(vv,rr) for vv,rr in zip([ids,lo,hi],ref))
            out=[]
            for key,den in [('s_all','n_all'),('s_dry','n_dry'),('n_below','n_all')]:
                arr=d[key].sum(0);n=d[den].sum(0)[idx]
                assert n.min()>0
                tmp=((1-frac)*arr[j0]+frac*arr[j1])/n[:,:,None]
                val=(tmp*weights[:,:,None]).sum(1)
                val[~mask]=np.nan
                out.append(val)
            A.append(out)
 mw=np.array([calendar.monthrange(2001,m)[1] for m in range(1,13)])/365
 z=np.average(A,axis=0,weights=mw)
 print('complete',np.isfinite(z[0]).sum(0))
 np.save(output,z)
if __name__=='__main__':fetch_normals()
