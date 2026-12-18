from layer_check import *
def audit():
    with open('layer_audit.csv','w') as f:
        w=csv.writer(f);w.writerow(['year','screened','available_vis','balanced','weather_coverage','both_years'])
        a=list(csv.reader(open('layer_obs.csv')))[1:]
        assert len(a)==2*len(candidates())
        for yr in ['2018','2022']:
            rows=[list(map(int,r[2:])) for r in a if r[1]==yr]
            w.writerow([yr,len(rows),sum(r[0]>0 for r in rows),sum(r[0]>=800 and r[5]>=10 for r in rows),sum(valid(r) for r in rows),np.isfinite(obs()[57:,[1,4]]).all(1).sum()])
    vals=np.load('layer_normals.npy')[0]
    arr=np.load('layer_dense.npy').mean(0)
    o=obs()
    z=np.array([v[2] for v in sites.values()])
    ja=np.array([s in S for s in sites])
    with open('layer_groups.csv','w') as f:
        w=csv.writer(f);w.writerow('panel n variable rho22 rho18 rho22_partial_height rho22_partial_height_country'.split())
        for label,h in [('Japan',ja),('JP300',ja&(z>=300)),('Europe',~ja)]:
            for nm,v in [('MCI30',vals[:,0]),('band30',mean600(vals)),('top30',vals[:,-1]),('MCI2',arr[0,:,0]),('band2',mean600(arr[0])),('shifted2',mean600(arr[1]))]:
                ok=h&np.isfinite(o[:,[1,4]]).all(1)&np.isfinite(v)
                if nm in ('MCI30','band30','top30'):ok&=np.isfinite(mean600(vals))
                if nm in ('MCI2','band2','shifted2'):ok&=np.isfinite(mean600(arr[1]))
                countries=np.array([d[3] for d in sites.values()])[ok]
                mat=np.column_stack([rankdata(z[ok]),*[countries==c for c in np.unique(countries)]])
                a=rankdata(np.c_[v[ok],o[ok,4]],axis=0)
                part=np.corrcoef((a-mat@np.linalg.lstsq(mat,a,rcond=None)[0]).T)[0,1]
                w.writerow([label,ok.sum(),nm,*np.round([spearmanr(v[ok],o[ok,4]).statistic,spearmanr(v[ok],o[ok,1]).statistic,partial(v[ok],o[ok,4],z[ok]),part],5)])
if __name__=='__main__':audit()
