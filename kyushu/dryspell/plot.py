"""Render aggregate checks, no location data."""
import pandas as pd,numpy as np,matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
plt.rcParams.update({'font.family':FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#afb9bc','text.color':'#16384b','axes.labelcolor':'#16384b'})
fig,(a,b)=plt.subplots(1,2,figsize=(11,5.3),gridspec_kw={'width_ratios':[1.15,1]})
fig.subplots_adjust(left=.14,right=.95,bottom=.28,top=.70,wspace=.36)
fig.text(.045,.91,'九州本土  ｜  雲の少ない時間のVPDに置き換えると、乾燥は何時間延びるか',fontsize=15,weight='bold')
fig.text(.045,.82,'高VPDの8月を3年分比較   ／   3,799格子   ／   VPD 0.5 kPa以上が6時間以上続いた区間の合計',fontsize=10.5)
t=pd.read_csv('dryspell/exposure.csv').query("scope=='all' and cutoff==0.5")
r=pd.read_csv('dryspell/models.csv').query("target=='family' and model=='duration' and width==0.5 and cutoff==0.5")
order=['2001','2013','2016','August','2020']
y=np.array([4,3,2,.65,-.7])
for ax in a,b:
    ax.axvline(0,c='#87949b',lw=1)
    ax.axhspan(.1,1.2,color='#edf4f5',zorder=-2)
    ax.set_yticks(y)
    ax.set_ylim(-1.38,4.6)
for method,offset,c,label in [('mean',.16,'#00695f','雲の少ない日の平均'),('near',-.16,'#ce6828','雲の少ない最寄りの日')]:
    v=t[t.method==method].set_index('panel').loc[order].diff_sustained.values
    a.scatter(v,y+offset,color=c,s=35,label=label)
    for i,x in enumerate(v):
        a.text(x+.04*max(abs(v)),y[i]+offset,f'{x:+.1f}',va='center',color=c,fontsize=9)
a.set_xlim(min(0,t.diff_sustained.min())-1,t.diff_sustained.max()*1.22+1)
a.set_yticklabels(['2001年8月','2013年8月','2016年8月','8月の3年平均','参考 2020年7月'])
a.set_xlabel('置換後 − 置換前（時間／月）')
a.set_title('月間の乾燥時間の差',pad=13)
b.set_yticklabels([])
b.set_title('この差を加えたコケシノブ科の記録予測',pad=13)
b.set_xlabel('対数損失の改善率（%）')
for j,method in enumerate(['mean','near']):
    for _,row in r[r.method==method].iterrows():
        if row.panel not in order:continue
        level=y[order.index(row.panel)]+(.16 if j==0 else -.16)
        color=['#00695f','#ce6828'][j]
        b.plot([row.lo,row.hi],[level]*2,color=color,lw=1.3)
        b.scatter(row.gain,level,c=color,s=32)
fig.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,.10))
fig.text(.045,.05,'右図の横線は空間区画を再抽出した中央95%範囲。正の値で予測改善。比較日は同一地点・同じ時刻帯から選定。',fontsize=9)
fig.savefig('dryspell/comparison.png',dpi=160)

t=pd.read_csv('dryspell/timing.csv').query("year!=2020")
fig,(a,b)=plt.subplots(2,1,figsize=(9,5.9),sharex=True)
fig.subplots_adjust(left=.115,right=.95,top=.76,bottom=.2,hspace=.26)
fig.text(.05,.91,'九州本土の乾燥年  ｜  VPDと地表付近の雲の日変化',fontsize=16,weight='bold')
fig.text(.05,.84,'2001・2013・2016年の8月  ／  3,799格子の平均  ／  網掛けは日本時間9〜17時台',fontsize=10)
for ax,k,title,col in [(a,'vpd','VPD（kPa）','#ac4c23'),(b,'replacements','置換対象の時間割合（%）','#00695f')]:
    ax.axvspan(8.5,17.5,color='#f2efe6')
    wide=t.pivot(index='jst',columns='year',values=k)
    if k=='replacements':wide=100*wide/31
    ax.fill_between(wide.index,wide.min(axis=1).values,wide.max(axis=1).values,color=col,alpha=.12)
    ax.plot(wide.index,wide.mean(axis=1),marker='o',markersize=3,color=col,lw=2)
    ax.set_ylabel(title)
    ax.set_ylim(bottom=0)
    ax.set_xlim(-.45,23.45)
    ax.grid(axis='y',alpha=.18)
b.set_xticks(range(24))
b.set_xlabel('時刻（日本時間）')
fig.text(.05,.055,'実線は3年平均、色帯は年別の最小〜最大。置換対象は地表高度の雲量が0.25以上で、同時刻に雲の少ない日が3日以上ある時間。',fontsize=8.7)
fig.savefig('dryspell/clock.png',dpi=160)
