import matplotlib.pyplot as plt
import csv
import numpy as np
from pathlib import Path
from matplotlib.lines import Line2D
rows=list(csv.DictReader(open('lift/field_pairs.csv')))
fig,axs=plt.subplots(1,2,figsize=(11,5.7),sharey=True)
fig.subplots_adjust(left=.095,right=.97,top=.74,bottom=.23,wspace=.18)
fig.text(.08,.91,'Does the terrain rise enough for saturation?',fontsize=20,weight='bold',color='#13383e')
fig.text(.08,.838,'Yakushima   /   62 matched southwest-facing pairs   /   600–800 m   /   Selected using the July wind and cloud-water fields',fontsize=10)
colors=['#03726c','#c55c2f']
for ax,m,name in zip(axs,[2,7],['1–7 February','1–7 July']):
    r=[x for x in rows if int(x['month'])==m and int(x['both_clear'])>0]
    arr=lambda k:np.array([int(x[k]) for x in r])
    n=arr('both_clear')
    for offset,measure in enumerate(['net','ridge']):
        y=np.stack([arr(k+'_'+measure) for k in 'AB'])*100/n
        x=np.array([offset*2.65,offset*2.65+1])
        ax.plot(x,y,color='#b8c8c9',alpha=.55,lw=.65,zorder=1)
        for j in range(2):
            ax.scatter(np.full(len(r),x[j]),y[j],s=14,alpha=.38,color=colors[offset],edgecolor='none',zorder=2)
            mean=y[j].mean()
            ax.scatter(x[j],mean,s=68,color=colors[offset],edgecolor='white',zorder=3)
            ax.text(x[j]+(-.12 if j==0 else .12),mean,f'{mean:.1f}',ha='right' if j==0 else 'left',va='center',color=colors[offset],fontsize=10,weight='bold')
        ax.text(x.mean(),104,['Target rise','Ridge only'][offset],ha='center',color=colors[offset],weight='bold')
    ax.set_title(name+' 2020',loc='left',pad=12,weight='bold')
    ax.set(xticks=[0,1,2.65,3.65],xticklabels=['A','B','A','B'],xlim=(-.6,4.3),ylim=(-3,112))
    ax.grid(axis='y',alpha=.23);ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('Share of jointly eligible samples (%)')
fig.text(.085,.11,'A = higher upwind skyline in July     /     B = lower skyline in July     /     Large dots = equal-pair means',fontsize=10)
fig.text(.085,.05,'Lines link paired sites. A dry parcel is evaluated from 5 km upwind, 100 m above terrain. These are model scenarios.',fontsize=9)
fig.savefig('Kiri_Lift_Pairs.png',dpi=175)
