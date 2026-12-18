from layer_gbif import *
from layer_normals import fetch_normals
from layer_check import mean600
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from pyproj import Transformer
import rasterio
def data():
 rr={t:records(k) for t,k in taxa.items()}
 xy=sorted(set(coord(r) for rows in rr.values() for r in rows if coord(r)))
 H={}
 for name in sorted(set(tile(*k) for k in xy)):
    pts=[k for k in xy if tile(*k)==name]
    with rasterio.open('Copernicus_DSM_COG_30_'+name+'_00_DEM.tif') as ds:
        for p,v in zip(pts,ds.sample(pts)):
            assert np.isfinite(v[0]) and -100<v[0]<4000
            H[p]=float(max(0,v[0]))
 sites={p:(*p,H[p],'JP') for p in xy}
 fetch_normals(sites,'plant_normals.npy')
 m,d,b=np.load('plant_normals.npy')
 vals=np.c_[[H[p] for p in xy],m[:,0],mean600(m),m[:,-1],mean600(d)]
 drytop=d[:,-1]
 wet,cd=np.load('plant_normals_wet.npy')
 p=wet[:,0]
 assert p.min()>0 and p.max()<1
 wetmean=(mean600(m)-mean600(cd))/p
 drymean=mean600(cd)/(1-p)
 lut={p:i for i,p in enumerate(xy)}
 proj=Transformer.from_crs(4326,6933,always_xy=True)
 with open('layer_plant_counts.csv','w') as cf,open('layer_plant_pairs.csv','w') as pf:
    c=csv.writer(cf);w=csv.writer(pf)
    c.writerow('sample taxon total japan jp_xy unique valid_surface valid_band'.split())
    w.writerow('sample first second variable pairs blocks mean_gap_m mean_km delta_pp lo hi'.split())
    for sample in ['all','specimens','precision10km']:
        ix=[]
        for t,rows in rr.items():
            records1=[r for r in rows if sample=='all' or (sample=='specimens' and r.get('basisOfRecord')=='PRESERVED_SPECIMEN') or (sample=='precision10km' and 0<(r.get('coordinateUncertaintyInMeters') or 1e20)<=10000)]
            I=[lut[coord(r)] for r in records1 if coord(r)]
            ix.append(set(I))
            c.writerow([sample,t,len(records1),sum(r.get('countryCode')=='JP' for r in records1),len(I),len(set(I)),*np.isfinite(vals[list(set(I)),1:3]).sum(0)])
        for u,v in [(1,0),(2,0),(2,1)]:
            A=np.array(sorted(ix[u]-ix[v]),int);B=np.array(sorted(ix[v]-ix[u]),int)
            def xyz(i):
                x,y=np.deg2rad(np.array(xy)[i]).T
                return 6371*np.c_[np.cos(x)*np.cos(y),np.sin(x)*np.cos(y),np.sin(y)]
            dist=cdist(xyz(A),xyz(B));gap=abs(vals[A,0,None]-vals[B,0])
            cost=np.where((dist<=100)&(gap<=100),dist/100+gap/100,1e6)
            aa,bb=linear_sum_assignment(cost);ok=cost[aa,bb]<1e6
            aa=aa[ok];bb=bb[ok]
            for var,k in [('surface_all',1),('surface_paired',1),('band',2),('top',3),('dry_band',4),('dry_top',3),('wet_frequency',2),('frequency_component',2),('wet_component',2),('dry_component',2),('band_minus_dry',2)]:
                h=np.isfinite(vals[A[aa],1 if var=='surface_all' else 2]+vals[B[bb],1 if var=='surface_all' else 2])
                a1,b1=aa[h],bb[h];a,b=A[a1],B[b1]
                if not len(a):continue
                pbar=(p[a]+p[b])/2
                freq=(p[a]-p[b])*(wetmean[a]+wetmean[b]-drymean[a]-drymean[b])/2
                wetpart=pbar*(wetmean[a]-wetmean[b])
                drypart=(1-pbar)*(drymean[a]-drymean[b])
                if var!='surface_all':assert np.allclose(freq+wetpart+drypart,vals[a,2]-vals[b,2])
                delta={'dry_top':drytop[a]-drytop[b],'wet_frequency':p[a]-p[b],'frequency_component':freq,'wet_component':wetpart,'dry_component':drypart,'band_minus_dry':vals[a,2]-vals[b,2]-vals[a,4]+vals[b,4]}
                d=100*delta.get(var,vals[a,k]-vals[b,k]);assert np.isfinite(d).all()
                mid=(np.array(xy)[a]+np.array(xy)[b])/2
                g=np.unique(np.floor(np.array(proj.transform(*mid.T)).T/100000),axis=0,return_inverse=True)[1].ravel()
                z=np.array([[sum(g==j),sum(d[g==j])] for j in np.unique(g)])
                r=z[np.random.default_rng(311).integers(len(z),size=(4999,len(z)))].sum(1)
                ci=np.percentile(r[:,1]/r[:,0],[2.5,97.5]) if len(z)>=5 else [np.nan,np.nan]
                w.writerow([sample,list(taxa)[u],list(taxa)[v],var,len(d),len(z),*np.round([gap[a1,b1].mean(),dist[a1,b1].mean(),d.mean(),*ci],5)])
if __name__=='__main__':data()
