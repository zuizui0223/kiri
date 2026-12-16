import numpy as np
import rasterio as rio
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
fig,axes=plt.subplots(3,4,figsize=(11,8.6))
fig.subplots_adjust(left=.15,right=.9,top=.81,bottom=.095,wspace=.03,hspace=.12)
fig.text(.04,.925,'How wind changes the map of cloud water',fontsize=21,weight='bold',color='#103c49')
fig.text(.04,.868,'1–7 February and 1–7 July 2020 UTC    /    Weekly means at terrain height    /    ERA5 model levels 91–137',fontsize=11)
for j,(tile,m,name) in enumerate([('N30E130',2,'Yakushima · Feb'),('N30E130',7,'Yakushima · Jul'),('N38E138',2,'North Sado · Feb'),('N38E138',7,'North Sado · Jul')]):
 with rio.open(f'flux/{tile}_{m:02d}.tif') as f:
    def band(key):return f.read(f.descriptions.index(key)+1,masked=True)
    r,c=np.where(~band('lwc_gm3').mask)
    for i,(v,top,color,label) in enumerate([(band('lwc_gm3')*1000,50,'#12506a','Cloud water\nmg / m³'),(band('horizontal')*1000,400,'#14735e','Horizontal\nmg / m² / s'),(band('slope_flux_1')*1000,100,'#a4471c','Into slope\nmg / m² / s')]):
        ax=axes[i,j]
        im=ax.imshow(v[r.min():r.max()+1,c.min():c.max()+1],vmin=0,vmax=top,aspect=1/np.cos(np.radians(f.bounds.bottom+.5)),interpolation='nearest',cmap=LinearSegmentedColormap.from_list('m',['#e5edef',color]))
        ax.set_axis_off()
        if i==0:ax.set_title(name,fontsize=11,weight='bold')
        if j==0:fig.text(.032,.7-i*.246,label,va='center',fontsize=11,weight='bold')
        if j==3:fig.colorbar(im,cax=fig.add_axes([.921,.62-i*.246,.011,.165]),extend='max')
fig.text(.035,.039,'North up. The bottom row projects horizontal transport onto the local slope. Actual deposition was not measured.',fontsize=10)
fig.savefig('Kiri_Flux.png',dpi=185)
