import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
plt.rcParams.update({'font.family':FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#adb6bb','text.color':'#163b4a'})
t=pd.read_csv('season/rotate.csv').query("region=='Kyushu' and scenario<12")
s=pd.read_csv('season/support.csv')
fig,(a,b)=plt.subplots(1,2,figsize=(11,5),gridspec_kw={'width_ratios':[1.5,1]})
fig.subplots_adjust(left=.085,right=.97,bottom=.26,top=.72,wspace=.36)
fig.text(.045,.90,'九州本土   ｜   乾燥のピークに合わせた山岳雲中指数（MCI）',fontsize=17,weight='bold')
fig.text(.045,.81,'1991–2020年の月別平年値   ／   905格子・24区画で空間交差検証   ／   対象種の記録は21格子',fontsize=10)
a.axhline(0,c='#999999',lw=.8);a.axvline(0,c='#bdc6cf',ls='--')
for name,q in t.groupby('taxon'):
 x=((q.scenario+5)%12)-5
 i=np.argsort(x.values)
 a.plot(x.values[i],q.total_pct.values[i],marker='o',ms=5,label=name if name!='family' else 'コケシノブ科全体',color='#0c7482' if name!='family' else '#cd652f')
a.legend(frameon=False,fontsize=9,loc='lower right')
a.set_xticks(range(-5,7));a.set_xlabel('VPD最大月からのずれ（月）');a.set_ylabel('対数損失の改善率（%）')
a.set_title('MCIを使う月をずらした場合',pad=11)
b.bar(s.bin,s.cases,color='#0c7482',width=.63)
for x,v,n in zip(s.bin,s.cases,s.n):b.text(x,v+.3,f'{v} / {n}',ha='center')
b.set_ylim(0,14);b.set_xticks([1,2,3,4],['低い','第2','第3','高い']);b.set_xlabel('VPD最大月のMCI四分位群');b.set_ylabel('対象種の記録格子数');b.set_title('Vandenboschia quelpaertensis',fontstyle='italic',pad=11)
fig.text(.045,.065,'左はMCI・二乗項・VPDとの交互作用を加えた合計の改善率。右は標高等を調整する前の集計。対象種の座標精度は全件不明。',fontsize=9)
fig.savefig('season/comparison.png',dpi=150)
