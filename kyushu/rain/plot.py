import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
plt.rcParams.update({'font.family':FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#adb6bb','text.color':'#163b4a'})
t=pd.read_csv('rain/weather.csv').query("scope=='all' and scenario in ['main','day']")
r=pd.read_csv('rain/results.csv').query("ref=='cloud' and model=='gaps' and region=='Kyushu'").set_index('scenario')
fig,(a,b)=plt.subplots(1,2,figsize=(11,5.2))
fig.subplots_adjust(left=.095,right=.97,bottom=.23,top=.73,wspace=.65)
fig.text(.05,.90,'少雨が続くときの雲水とコケシノブ科の記録',fontsize=18,weight='bold')
fig.text(.05,.82,'2020年7月のERA5   ／   毎時降水量 0.1 mm未満   ／   地表高度の雲量 0.25以上・液水量 10 mg/m³以上',fontsize=10)
a.set_xticks([0,1],['九州本土','屋久島'])
a.set_ylabel('対象時間に占める割合（%）');a.set_ylim(0,9)
a.set_title('少雨の継続時間別にみた雲水の出現',pad=12)
for name,label,col,off in [('main','6時間以上','#126783',-.18),('day','24時間以上','#d67442',.18)]:
 vals=t[t.scenario==name].fraction*100
 a.bar(np.arange(2)+off,vals,.32,color=col,label=label)
 for j,v in enumerate(vals):a.text(j+off,v+.2,f'{v:.2f}%',ha='center')
a.legend(frameon=False,ncol=2,loc='upper center')
r=r.loc[['pooled','even_odd','odd_even','source','trace','day','nearest','strict']]
b.set_yticks(np.arange(8),['全期間','偶数年→奇数年','奇数年→偶数年','提供元を分離','0.01 mm未満','24時間以上','最近傍の降水量','最低層代用なし'])
b.axvline(0,color='#8b989d',ls='--');b.invert_yaxis()
b.errorbar(r.gain_pct,np.arange(8),xerr=[r.gain_pct-r.low,r.high-r.gain_pct],fmt='o',capsize=3,color='#126783')
b.set_title('本土で少雨時の雲水指標を追加した効果',pad=12)
b.set_xlabel('対数損失の改善率（%）')
fig.text(.05,.07,'右図は標高・採集状況・VPD・降水・月間の雲水を調整。横線は評価区画の復元抽出による中央95%範囲。',fontsize=9)
fig.savefig('rain/comparison.png',dpi=150)
