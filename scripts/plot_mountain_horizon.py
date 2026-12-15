import numpy as np
import matplotlib.pyplot as plt
import rasterio as rio
import csv
from scipy.ndimage import map_coordinates
from scripts.mountain_horizon import load_grid
from matplotlib.colors import LinearSegmentedColormap
with open('horizon/pair_check.csv') as f:
    pairs=[x for x in csv.DictReader(f) if x['retained']=='1']
pair=pairs[:2]
fig,ax=plt.subplots(1,2,figsize=(11,5.5))
fig.subplots_adjust(left=.045,right=.965,bottom=.22,top=.76,wspace=.24)
fig.text(.05,.918,'Similar slopes, different terrain upwind',fontsize=21,weight='bold',color='#113c44')
fig.text(.05,.84,'Yakushima    /    1–7 July 2020 UTC    /    Two southwest-facing sites at 669 m',fontsize=12)
with rio.open('horizon/N30E130_07.tif') as f:
    v=f.read(7,masked=True)*100
    r,c=np.where(~v.mask)
    im=ax[0].imshow(v[r.min():r.max()+1,c.min():c.max()+1],vmin=0,vmax=100,aspect=1.16,cmap=LinearSegmentedColormap.from_list('a',['#d9e8e8','#55a6a1','#13425d']))
    ax[0].set_axis_off()
    fig.colorbar(im,cax=fig.add_axes([.085,.157,.334,.017]),orientation='horizontal')
    fig.text(.056,.044,'Share of potential slope flux with a skyline ≥ 10° (%)',fontsize=9)
grid=load_grid('N30E130')
for x,name,col in zip(pair,'AB',['#bb4818','#145575']):
    i,j=int(x['row']),int(x['col'])
    ax[0].scatter(j-c.min(),i-r.min(),s=85,facecolor=col,edgecolor='white',linewidth=1.6)
    ax[0].text(j-c.min()+6,i-r.min()-8,name,fontsize=12,weight='bold',color=col,bbox=dict(facecolor='white',edgecolor='none',pad=1))
    d=np.arange(0,5001,25)
    theta=np.radians(225)
    z=map_coordinates(grid,[i-d*np.cos(theta)*1200/111132,j+d*np.sin(theta)*1200/(111320*np.cos(np.radians(float(x['lat']))))],order=1)
    ax[1].plot(d/1000,z,lw=2.4,color=col,label='Site '+name)
ax[1].plot(d/1000,669+d*np.tan(np.radians(10)),ls='--',color='#596370',label='10° reference')
ax[1].set(xlim=(0,5),xlabel='Distance toward southwest (km)',ylabel='Terrain elevation (m)')
ax[1].spines[['top','right']].set_visible(False);ax[1].grid(alpha=.2);ax[1].legend(frameon=False,loc='best')
fig.text(.555,.045,'Profile at 225°. The map uses hourly wind directions.',fontsize=9)
fig.savefig('Kiri_Horizon.png',dpi=180)
