import numpy as np
import matplotlib.pyplot as plt
import rasterio
from matplotlib.colors import LinearSegmentedColormap
def draw(tile,title,limits):
    fig,axs=plt.subplots(2,3,figsize=(10,7.7))
    fig.subplots_adjust(left=.108,right=.975,top=.79,bottom=.18,hspace=.11,wspace=.08)
    fig.text(.06,.92,title+'   /   Where high cloud fraction persists',fontsize=18,weight='bold',color='#0b3841')
    fig.text(.06,.865,'2020    /    First seven days of each month in UTC    /    Model cloud fraction ≥ 0.50 at terrain height',fontsize=10)
    colors=['#126676','#9b5718','#574888']
    for i,m in enumerate([2,7]):
        with rasterio.open(f'hourly/{tile}_2020{m:02d}.tif') as f:
            mask=f.read(1)!=f.nodata
            r,c=np.where(mask)
            block=np.s_[r.min()-5:r.max()+6,c.min()-5:c.max()+6]
            for j,(key,label) in enumerate(zip(['samples','starts','longest_samples'],['At or above threshold','Observed starts','Longest run'])):
                ax=axs[i,j]
                v=f.read(f.descriptions.index('cf50_'+key)+1,masked=True)[block]
                cm=LinearSegmentedColormap.from_list('terrain',['#e0e9eb',colors[j]])
                im=ax.imshow(v,cmap=cm,vmin=0,vmax=limits[j],interpolation='nearest',aspect=1/np.cos(np.radians(f.bounds.bottom+.5)))
                ax.set_xticks([]);ax.set_yticks([])
                for sp in ax.spines.values():sp.set_visible(False)
                if i==0:ax.set_title(label,fontsize=12,weight='bold')
                if j==0:ax.set_ylabel(['February','July'][i],fontsize=12,weight='bold')
                if i==1:
                    cb=fig.colorbar(im,cax=fig.add_axes([.136+j*.296,.132,.22,.013]),orientation='horizontal',extend='max')
                    cb.ax.tick_params(labelsize=8)
                    cb.set_label(['Hourly samples','Starts per week','Consecutive samples'][j],fontsize=9)
    fig.text(.06,.022,'North up    /    White = outside supported area    /    Runs can extend beyond the observation window.',fontsize=9)
    fig.savefig(f'Kiri_{tile}.png',dpi=185)
if __name__=='__main__':
    draw('N30E130','Yakushima',[48,12,24])
    draw('N38E138','North Sado',[36,14,12])
