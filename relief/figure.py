import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family']='Noto Sans CJK JP'
e=pd.read_csv('events.csv.gz').query('kind=="onset" and cut==0 and n>0')
c=pd.read_csv('cell.csv').query('cut==0 and minctrl==1')
o=pd.read_csv('records.csv')
o=o[(o.cohort=='new')&~o.unit.isin(o[o.cohort=='old'].unit)]
d=o.groupby('unit').target.max().to_frame().join(o.merge(c,on='cell').groupby('unit').relief.mean(),how='inner')
fig,(a,b)=plt.subplots(1,2,figsize=(11,5.5))
fig.subplots_adjust(left=.09,right=.96,top=.74,bottom=.24,wspace=.34)
fig.text(.04,.9,'台湾中南部  |  雲の出現時のVPDとコケシノブ科の記録',fontsize=18,color='#163348')
fig.text(.04,.82,'2020年6〜8月の毎時再解析。緩和量は、地表高度の雲量がゼロの場合の推定VPDから実際の再解析値を引いた値。',fontsize=10)
for col,label,color in [('estimated','雲量ゼロの推定','#b86530'),('observed','雲の出現時','#087969')]:
 x=e[col].values
 a.hist(x,bins=np.arange(0,1.01,.04),histtype='step',linewidth=2,color=color,label=f'{label}  {x.mean():.3f}')
 a.axvline(x.mean(),color=color,linestyle=':',lw=1.3)
a.set_xlim(0,1.03);a.set_xlabel('VPD（kPa）');a.set_ylabel('画素・時刻の件数');a.legend(frameon=False,fontsize=9)
a.set_title('比較できた2,336件の分布',fontsize=12)
b.axhline(0,color='#a5b0b2')
for j,color in enumerate(['#697e91','#087969']):
 x=d[d.target==j].relief.to_numpy()
 b.scatter(j+np.random.default_rng(22).uniform(-.19,.19,len(x)),x,color=color,alpha=.57,s=24,edgecolor='none')
 b.plot([j-.23,j+.23],[x.mean()]*2,color='#102d40',lw=2)
 b.text(j+.25,x.mean(),f'{x.mean():.3f}',va='center',fontsize=10)
b.set_xlim(-.48,1.61);b.set_xticks([0,1],['他のシダのみ（109）','コケシノブ科あり（11）'])
b.set_title('新しい120格子での未調整の比較',fontsize=12)
b.set_ylabel('推定緩和量（kPa）')
for ax in [a,b]:
 ax.spines[['right','top','left']].set_visible(False);ax.tick_params(length=0,pad=5);ax.set_axisbelow(True);ax.yaxis.grid(alpha=.15)
fig.text(.04,.065,'右図の横線は平均。標高などを調整すると正の対応は残らず、雲による因果効果は特定できない。',fontsize=10,color='#435665')
fig.savefig('Kiri_VPD_relief.png',dpi=175)
