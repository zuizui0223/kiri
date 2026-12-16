from pathlib import Path
from vertical_shape import write
import csv
import numpy as np
import matplotlib.pyplot as plt
with open('diel/profiles.csv') as f:raw=list(csv.DictReader(f))
with open('shape/seasons.csv') as f:seasons=list(csv.DictReader(f))
fig,ax=plt.subplots(1,2,figsize=(11,5.5))
fig.subplots_adjust(left=.09,right=.97,top=.74,bottom=.23,wspace=.25)
fig.text(.088,.91,'Yakushima   /   How much of the mountain column is included?',fontsize=17,weight='bold',color='#103745')
fig.text(.088,.837,'2011–2020    •    Fixed locations on terrain at 300–400 m    •    Monthly means weighted by calendar days',fontsize=10)
results=[]
for s in ['pooled','day','night','equal']:
 d={(int(x['month']),int(x['altitude_m'])):float(x['cf']) for x in raw if x['tile']=='N30E130' and x['stratum']==s}
 h=np.arange(400,1951,50)
 a,b=[100*np.average([[d[m,z] for z in h] for m in months],weights=days,axis=0) for months,days in [([12,1,2],[31,31,28]),([6,7,8],[30,31,31])]]
 t=[r for r in seasons if r['tile']=='N30E130' and r['stratum']==s]
 tops=np.array([int(r['top_m']) for r in t])
 delta=np.array([100*(float(r['winter_cf'])-float(r['summer_cf'])) for r in t])
 for name,levels,x in [('at_height',h,a-b),('window_mean',tops,delta)]:
  for k in np.where(np.diff(np.sign(x))!=0)[0]:
   results.append(dict(stratum=s,measure=name,lower_m=levels[k],upper_m=levels[k+1],lower_delta_pp=x[k],upper_delta_pp=x[k+1]))
 if s=='pooled':
  for y,label,color in [(a,'Winter (DJF)','#136785'),(b,'Summer (JJA)','#c4561a')]:
   ax[0].plot(h,y,lw=2.7,label=label,color=color)
  ax[0].legend(frameon=False,loc='upper left')
  ax[0].set(xlabel='Model altitude (m)',ylabel='Cloud fraction (%)',xlim=(400,1950),ylim=(0,32))
  ax[1].axhline(0,color='#6e797c')
  ax[1].plot(tops,delta,color='#156d5e',lw=2.7)
  for k in [4,-1]:
   ax[1].scatter(tops[k],delta[k],s=40,color='#156d5e')
   ax[1].annotate(f'{int(tops[k]):,} m   {delta[k]:+.2f} pp',(tops[k],delta[k]),xytext=((-6,10) if k==-1 else (12,-15)),textcoords='offset points',ha=('right' if k==-1 else 'left'),fontsize=9)
  ax[1].set(xlabel='Upper limit of the average starting at 400 m',ylabel='Winter minus summer (percentage points)',ylim=(-6,10),xlim=(990,2000))
for p,title in zip(ax,['A    Cloud fraction at each altitude','B    Difference between vertical averages']):
 p.set_title(title,loc='left',weight='bold',fontsize=12,pad=12)
 p.grid(alpha=.17);p.spines[['top','right']].set_visible(False)
fig.text(.09,.065,'The crossing in B depends on the lower limit. It is not a cloud boundary or a measured fog altitude.',fontsize=10)
fig.savefig('Kiri_Shape.png',dpi=175)
write(Path('shape/crossings.csv'),results)
