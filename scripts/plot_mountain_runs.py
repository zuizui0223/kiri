import csv
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from scripts.mountain_runs import write,runs
with open('hourly/series.csv') as f:data=list(csv.DictReader(f))
def series(tile,m,h):
    return np.array([float(r['cf']) for r in data if r['tile']==tile and int(r['month'])==m and r['height_gpm']==str(h)])
out=[]
fig,axes=plt.subplots(2,2,figsize=(11,5.8),sharex=True,sharey=True)
fig.subplots_adjust(top=.76,bottom=.25,left=.09,right=.97,hspace=.38,wspace=.10)
fig.text(.09,.908,'One week above each mountain, hour by hour',color='#123c42',weight='bold',fontsize=19)
fig.text(.09,.847,'2020    /    Fixed terrain at 300–400 m    /    Hourly snapshots averaged over locations    /    Model altitude in geopotential metres',fontsize=10)
cm=LinearSegmentedColormap.from_list('cloud',['#f5f2e6','#b4ded5','#19898e','#11324b'])
cm.set_bad('#c69090')
heights=["DSM",750,1050,1550,2000,2500,3000,3150]
for i,(tile,title) in enumerate([('N38E138','North Sado'),('N30E130','Yakushima')]):
 for j,m in enumerate([2,7]):
    ax=axes[i,j];x=np.array([series(tile,m,h) for h in heights])
    im=ax.imshow(x,origin='lower',aspect='auto',vmin=0,vmax=1,cmap=cm,interpolation='nearest',extent=[0,168,-.5,7.5])
    ax.set_yticks(range(8),['DSM']+[f'{h:,}' for h in heights[1:]],fontsize=8)
    ax.set_xticks(np.arange(12,168,24),['Day '+str(d) for d in range(1,8)],fontsize=8)
    for t in range(24,168,24):ax.axvline(t,color='white',lw=1)
    ax.set_title(title+'    /    '+('1–7 February' if m==2 else '1–7 July'),loc='left',fontsize=11,weight='bold')
    for h,y in zip(heights,x):
        for cut in [.25,.5,.75]:
            for step in [1,3,6]:
                for phase in range(step):
                    a=y[phase::step];r=runs(a,cut)
                    out.append(dict(tile=tile,month=m,height_gpm=h,cut=cut,step_h=step,offset_h=phase,
                        n_valid=np.isfinite(a).sum(),positive=int((a>=cut).sum()),fragments=len(r),known_starts=sum(not l for _,_,l,_ in r)))
fig.colorbar(im,cax=fig.add_axes([.09,.123,.39,.026]),orientation='horizontal')
fig.text(.09,.038,'Model cloud fraction',fontsize=9)
fig.text(.55,.112,'DSM = terrain height     /     Days start at 00 UTC',fontsize=10)
fig.text(.55,.066,'Rows show selected levels at unequal intervals.',fontsize=9)
fig.savefig('Kiri_Hourly.png',dpi=180)
write('hourly/cadence.csv',out)
