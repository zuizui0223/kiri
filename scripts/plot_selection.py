import csv
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
with open('selection/selection.csv') as f:
    rows=list(csv.DictReader(f))
fig,axs=plt.subplots(2,1,figsize=(9,6.3))
fig.subplots_adjust(top=.81,bottom=.14,hspace=.43,left=.12,right=.97)
fig.text(.06,.93,'How well does the annual map represent each month?',weight='bold',fontsize=17,color='#123941')
fig.text(.06,.87,'Monthly model cloud fraction in the top 20% of mountain area, selected by annual or monthly mean',fontsize=10)
for ax,t,title in zip(axs,['N38E138','N30E130'],['North Sado','Yakushima area']):
    d=[r for r in rows if r['tile']==t and r['q']=='0.2' and r['season'].isdigit()]
    for k,label,c,style in [('season_choice','Monthly selection','#117867','o-'),('annual_choice','Annual selection','#c34e19','.--')]:
        ax.plot(range(1,13),[float(r[k]) for r in d],style,label=label,color=c,linewidth=2,markersize=6)
    ax.set_title(title,loc='left',weight='bold')
    ax.set_ylim(bottom=0)
    ax.set_xticks(range(1,13))
    ax.axvspan(5.5,8.5,color='#e3eced',zorder=-3)
    ax.grid(axis='y',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
    ax.set_ylabel('Cloud fraction')
axs[0].legend(frameon=False)
axs[1].set_xlabel('Month')
fig.text(.07,.025,'2011–2020  /  DSM surface model diagnostic  /  Shading marks June to August. The two panels use different vertical scales.',fontsize=9)
fig.savefig('Kiri_Selection.png',dpi=165)
