import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
plt.rcParams.update({'font.family':FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#adb6bb','text.color':'#163b4a'})
t=pd.read_csv('rewet/terrain.csv').query("support=='all'")
r=pd.read_csv('rewet/tests.csv').query("scenario=='primary' and method=='community'")
fig,(a,b)=plt.subplots(1,2,figsize=(11,5.2))
fig.subplots_adjust(left=.13,right=.97,bottom=.25,top=.74,wspace=.57)
fig.text(.05,.90,'乾燥後の雲水とコケシノブ科の記録',fontsize=18,weight='bold')
fig.text(.05,.82,'2020年7月のERA5をシダの記録地点に補間    ／    VPD 0.5 kPa以上への移行から24時間を追跡',fontsize=10)
a.set_yticks(range(6),['250 m未満','250–500','500–750','750–1,000','1,000–1,500','1,500 m以上'])
a.set_xlabel('雲水の条件を満たした割合（%）')
a.set_xlim(-2,75)
a.set_title('標高帯別の雲水との接触機会',pad=10)
b.set_yticks(range(6),['24時間以内','待ち時間の短さ','連続乾燥の短さ','積算雲水量','日付ずらしとの差','6時間以内'])
b.invert_yaxis();b.axvline(.5,color='#8b989d',ls='--',lw=1)
b.set_title('シダ群集からの記録識別',pad=10)
b.set_xlabel('AUC（破線は0.5）')
for area,name,cl,of in [('Kyushu','九州本土','#176b8f',.11),('Yakushima','屋久島','#c45d24',-.11)]:
 q=t[t.region==area];pos=np.arange(6)+of
 a.scatter(q.rate*100,pos,color=cl,label=name,s=35)
 for x,y,n in zip(q.rate*100,pos,q.n):a.text(x+1.8,y,str(n),va='center',fontsize=8,color=cl)
 u=r[r.region==area].set_index('metric').loc[['return24','fast','short','liquid','excess','return6']]
 b.scatter(u.auc,pos,color=cl,s=36)
a.grid(axis='x',alpha=.15);b.grid(axis='x',alpha=.15)
fig.legend(loc='lower left',bbox_to_anchor=(.04,.085),ncol=2,frameon=False)
fig.text(.05,.046,'左の数字は地点数。右は九州本土3,875格子、屋久島92格子。雲水の条件は地表高度の雲量0.25以上・液水量10 mg/m³以上。',fontsize=9)
fig.savefig('rewet/comparison.png',dpi=145)
