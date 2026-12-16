import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import rasterio as rio
import numpy as np
fig,axes=plt.subplots(3,4,figsize=(11,8.6))
fig.subplots_adjust(top=.8,bottom=.095,left=.158,right=.90,wspace=.03,hspace=.095)
fig.text(.05,.926,'Mountain cloud gaps and sampling losses',fontsize=21,color='#133d45',weight='bold')
fig.text(.05,.871,'1–7 February and 1–7 July 2020 UTC    /    Terrain-level model cloud fraction    /    Threshold 0.50',fontsize=11)
for j,(tile,m,name) in enumerate([('N30E130',2,'Yakushima · Feb'),('N30E130',7,'Yakushima · Jul'),('N38E138',2,'North Sado · Feb'),('N38E138',7,'North Sado · Jul')]):
 with rio.open(f'cadence/{tile}_{m:02d}.tif') as f:
    def band(key):return f.read(f.descriptions.index(key)+1,masked=True)
    r,c=np.where(~band('starts').mask)
    for i,(v,top,color,label) in enumerate([(band('starts')-band('detected_3h'),4,'#a14f1c','Lost starts\n3-hourly'),(band('starts')-band('detected_6h'),7,'#83395a','Lost starts\n6-hourly'),(band('gap'),168,'#135469','Longest gap\nhourly samples')]):
        ax=axes[i,j]
        im=ax.imshow(v[r.min():r.max()+1,c.min():c.max()+1],vmin=0,vmax=top,aspect=1/np.cos(np.radians(f.bounds.bottom+.5)),interpolation='nearest',cmap=LinearSegmentedColormap.from_list('m',['#e5edef',color]))
        ax.set_xticks([]);ax.set_yticks([])
        for sp in ax.spines.values():sp.set_visible(False)
        if i==0:ax.set_title(name,fontsize=11,fontweight='bold')
        if j==0:fig.text(.035,.692-i*.24,label,va='center',fontsize=11,weight='bold')
        if j==3:fig.colorbar(im,cax=fig.add_axes([.921,.608-i*.24,.011,.165]),extend='max' if i<2 else 'neither')
fig.text(.035,.043,'Losses are weekly counts averaged over all offsets. Gaps include runs cut off by the week boundaries.',fontsize=10)
fig.savefig('Kiri_Cadence.png',dpi=170)
