import numpy as np
import matplotlib.pyplot as plt
import rasterio
from matplotlib.colors import LinearSegmentedColormap
import csv
with open('liquid/bands.csv') as f: data=list(csv.DictReader(f))
fig,axs=plt.subplots(2,3,figsize=(11.5,7.3))
fig.subplots_adjust(left=.078,right=.965,top=.77,bottom=.18,hspace=.28,wspace=.2)
fig.text(.06,.918,'Mountain cloud water and episode frequency',weight='bold',fontsize=21,color='#103934')
fig.text(.06,.853,'ERA5 at terrain height    /    1–7 February and 1–7 July 2020 UTC    /    Model grid-mean liquid water',fontsize=11)
cm=LinearSegmentedColormap.from_list('water',['#e4eef2','#7bbfba','#177279','#12314f'])
for i,(tile,name) in enumerate([('N30E130','Yakushima'),('N38E138','North Sado')]):
 for j,(month,mname) in enumerate([(2,'February'),(7,'July')]):
    ax=axs[i,j]
    with rasterio.open(f'liquid/{tile}_{month:02d}.tif') as f:
        v=f.read(1,masked=True)*1000
        r,c=np.where(~v.mask)
        im=ax.imshow(v[r.min():r.max()+1,c.min():c.max()+1],vmin=0,vmax=50,cmap=cm,interpolation='nearest',aspect=1/np.cos(np.radians(f.bounds.bottom+.5)))
    ax.set_axis_off()
    ax.set_title(name+' · '+mname,fontsize=11,weight='bold')
    a=[x for x in data if x['tile']==tile and int(x['month'])==month and int(x['base_m'])>=0]
    h=np.array([float(x['base_m'])+100 for x in a])
    for k,key in enumerate(['mean_g_m3','cf50_starts']):
        x=np.array([float(v[key]) for v in a]);x=x/x.max()
        axs[i,2].plot(x,h,color=['#306aa6','#c25e22'][j],marker=['o','s'][k],ms=4,linestyle=['-','--'][k],label=mname+[' water',' starts'][k])
 ax=axs[i,2];ax.set_xlim(-.04,1.06);ax.set_ylim(180,2000 if i==0 else 1200)
 ax.set_ylabel('Elevation (m)',fontsize=9);ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.2)
 ax.set_title('Relative values by elevation',fontsize=11,weight='bold')
fig.colorbar(im,cax=fig.add_axes([.104,.112,.475,.021]),orientation='horizontal',extend='max')
fig.text(.105,.042,'Weekly mean liquid water (mg/m³)   /   White = outside coverage',fontsize=10)
axs[1,2].legend(loc='upper center',bbox_to_anchor=(.48,-.12),fontsize=8,ncol=2,frameon=False)
fig.text(.655,.032,'Each series is scaled to its own highest band.',fontsize=9)
fig.savefig('Kiri_LWC.png',dpi=175)
