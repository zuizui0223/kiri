import numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
fig,axes=plt.subplots(1,4,figsize=(11,5),sharey=True)
fig.subplots_adjust(left=.08,right=.98,wspace=.16,top=.75,bottom=.23)
fig.text(.076,.91,'Cloud profiles above the same mountain locations',fontsize=19,weight='bold',color='#103745')
fig.text(.077,.843,'2011–2020    /    Terrain elevation 300–400 m    /    Model altitude in metres',fontsize=10)
colors=['#c15918','#12647b']
for ax,(t,m,title,lim) in zip(axes,[('N30E130',2,'Yakushima   ·   Feb',42),('N30E130',7,'Yakushima   ·   Jul',9),('N30E130',9,'Yakushima   ·   Sep',9),('N38E138',7,'North Sado   ·   Jul',9)]):
 d=np.load('diel/'+t+'.npz');h=d['altitude_m']
 ax.set(xlim=(0,lim),ylim=(350,2000),xticks=np.linspace(0,lim,4),yticks=range(400,2001,400))
 ax.set_title(title,loc='left',fontsize=11,weight='bold')
 ax.grid(color='#e1eaeb');ax.spines[['top','right']].set_visible(False)
 if h[-1]==1200:
  ax.axhspan(1200,2000,color='#edf1f3');ax.text(4.5,1600,'Above data limit',ha='center',color='#566876',fontsize=9)
 for x,color in zip(d['cf'][m-1],colors):
  y=np.average(x,axis=0,weights=d['area_weight'])*100
  k=y.argmax()
  ax.plot(y,h,color=color,lw=2.5)
  ax.scatter(y[k],h[k],marker='^' if k==len(y)-1 else 'o',s=58,color=color,edgecolor='white',zorder=3)
fig.legend([Line2D([],[],color=c,lw=3) for c in colors],['Day','Night'],loc='upper right',bbox_to_anchor=(.98,.89),ncol=2,frameon=False)
fig.text(.08,.1,'Model cloud fraction (%)     /     February uses a wider scale. Dots mark maxima, the triangle marks an upper-limit maximum.',fontsize=10)
fig.savefig('Kiri_Diel.png',dpi=175)
