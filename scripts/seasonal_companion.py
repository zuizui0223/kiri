"""Kiri V2 compact model CF and seasonal maps. Run in delivery root."""
from scripts.seasonal_mountain_overlap import *
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.stats import spearmanr
out=Path('out')
fig,ax=plt.subplots(2,2,figsize=(11,9),layout='constrained')
cols=['#dfe6e8','#295b9e','#db7728','#177364']
extra=[]
for j,tile in enumerate(['N38E138','N30E130']):
    p=Path('cloud')/tile
    tr=Affine(*json.loads((p/'manifest.json').read_text())['grid']['transform'])
    z=np.load(p/'summary.npz')
    m=(z['mountain_class']>0)&(z['lowest_level_substitution_share']==0)
    assert m.sum()==(z['mountain_class']>0).sum()
    path=out/(tile+'_v2_uint16.tif')
    with rio.open(path,'w',driver='COG',count=15,dtype='uint16',width=1200,height=1200,transform=tr,crs='EPSG:4326',nodata=65535,compress='DEFLATE',overview_resampling='nearest') as ds:
        ds.scales=(.00002,)*15
        ds.update_tags(period='2011-2020',quantity='uncalibrated model CF at DSM',domain='full tile mountain mask, zero substitution',aggregation='v2 pooled native day/night contributions')
        for i,k in enumerate(names,1):
            a=np.full(m.shape,65535,np.uint16)
            a[m]=np.rint(z[k][m].astype(float)/.00002)
            ds.write(a,i);ds.set_band_description(i,k)
    with rio.open(path) as ds:
        assert ds.tags(ns='IMAGE_STRUCTURE')['LAYOUT']=='COG'
        for i,k in enumerate(names,1):
            a=ds.read(i)
            assert np.array_equal(a!=65535,m) and np.max(abs(a[m]*ds.scales[i-1]-z[k][m]))<.00001000001
    def get(k):
        with rio.open(out/(tile+'_'+k+'.tif')) as ds:return ds.read(1)
    cl=get('season_class'); d=get('winter_cf');s=get('summer_cf'); c=get('monthly_top20_count')
    mask=cl!=-9999
    r,col=np.where(mask)
    w=np.cos(np.radians(tr.f+(r+.5)*tr.e))
    for key,data in [('native',np.array([z[k][mask] for k in names[1:13]],float)),('uint16',None)]:
        if data is None:
            with rio.open(path) as ds:data=np.array([ds.read(i)[mask]*ds.scales[i-1] for i in range(2,14)])
        a=np.average(data[[11,0,1]],axis=0,weights=days[[11,0,1]])
        b=np.average(data[5:8],axis=0,weights=days[5:8])
        u=top(a,w,.2);v=top(b,w,.2)
        if key=='native':assert np.array_equal(u.astype(int)+2*v,cl[mask])
        extra.append(dict(tile=tile,precision=key,summer_higher_area_share=w[b>a].sum()/w.sum(),spearman=float(spearmanr(a,b).statistic),retained=w[u&v].sum()/w[u].sum()))
    box=np.s_[r.min():r.max()+1,col.min():col.max()+1]
    for row,arr in enumerate([cl,c]):
        a=ax[row,j]
        data=np.ma.masked_equal(arr[box],-9999)
        im=a.imshow(data,cmap=ListedColormap(cols) if row==0 else 'viridis',vmin=0,vmax=3 if row==0 else 12,interpolation='nearest',aspect=1/np.cos(np.radians(tr.f-.5)))
        a.axis('off')
        if row==0:a.set_title(['North Sado  |  97.0% retained','Yakushima area  |  0% retained'][j],weight='bold')
fig.suptitle('Where does model cloud fraction stay high?   /   2011–2020',fontsize=16,weight='bold')
fig.legend(handles=[Patch(color=k,label=l) for k,l in zip(cols,['Neither','Winter only','Summer only','Both'])],loc='outside lower center',ncol=4,frameon=False)
fig.colorbar(im,ax=ax[1,:],orientation='horizontal',fraction=.05,pad=.03,label='Months in the local top 20% by area  /  12 monthly means',ticks=range(0,13,2))
fig.savefig('Kiri_Seasonal.png',dpi=160)
write(out/'precision.csv',extra)
print(extra)
