import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import rasterio as rio
fig,axes=plt.subplots(3,4,figsize=(11.5,9.25))
fig.subplots_adjust(left=.186,right=.907,top=.825,bottom=.106,hspace=.148,wspace=.065)
fig.text(.038,.93,'Where could upslope air reach saturation?',weight='bold',fontsize=22,color='#123844')
fig.text(.038,.882,'1–7 February and 1–7 July 2020 UTC    /    5 km upwind start    /    100 m above terrain    /    Hourly ERA5 and GLO-90',fontsize=11)
for j,(tile,m,name) in enumerate([('N30E130',2,'Yakushima · Feb'),('N30E130',7,'Yakushima · Jul'),('N38E138',2,'North Sado · Feb'),('N38E138',7,'North Sado · Jul')]):
 with rio.open(f'lift/{tile}_{m:02d}.tif') as f:
    def read(key):return f.read(f.descriptions.index(key)+1,masked=True)
    r,c=np.where(~read('valid').mask)
    den=read('clear')
    for i,(key,color,label) in enumerate([('high_clear','#815586','High terrain\nupwind'),('net','#026c77','Enough net rise\nto target'),('ridge_only','#ad4e19','Enough rise only\nat earlier terrain')]):
        v=np.ma.masked_where(den<12,read(key)/den*100)
        ax=axes[i,j]
        im=ax.imshow(v[r.min():r.max()+1,c.min():c.max()+1],vmin=0,vmax=100,aspect=1/np.cos(np.radians(f.bounds.bottom+.5)),interpolation='nearest',cmap=LinearSegmentedColormap.from_list('m',['#e9edef',color]))
        ax.set_axis_off()
        if i==0:ax.set_title(name,fontsize=11,weight='bold')
        if j==0:fig.text(.031,.71-i*.244,label,va='center',fontsize=11,weight='bold')
        if j==3:
            cb=fig.colorbar(im,cax=fig.add_axes([.924,.625-i*.245,.011,.165]),ticks=[0,25,50,75,100])
            cb.ax.set_title('%',fontsize=10)
fig.text(.037,.055,'Percent of eligible samples at each location. High terrain means a skyline angle ≥10°. The top row can overlap either lower row.',fontsize=10)
fig.text(.037,.025,'White = outside coverage or fewer than 12 eligible samples. The two lower rows are dry-lift scenarios, not observed cloud frequencies.',fontsize=10)
fig.savefig('Kiri_Lift.png',dpi=175)
