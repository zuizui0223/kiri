import pandas as pd,numpy as np,matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
plt.rcParams.update({'font.family':FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#afb9bc','text.color':'#16384b','axes.labelcolor':'#16384b'})
fig,(a,b)=plt.subplots(1,2,figsize=(11.6,5.2),gridspec_kw={'width_ratios':[1,1.15]})
fig.subplots_adjust(left=.17,right=.965,bottom=.26,top=.70,wspace=.55)
fig.text(.046,.903,'九州本土  ｜  雲が少ない時間とのVPD差とシダの記録',fontsize=17,weight='bold')
fig.text(.046,.819,'2020年7月のERA5  ／  他のシダが記録された3,799格子  ／  コケシノブ科の記録あり511格子',fontsize=11)
names=['family','Lepisorus microphyllus','Dryopteris maximowicziana']
c=['#156956','#256395','#ab5529']
d=pd.read_csv('shared/means.csv').query("scenario=='main'")
for i,(k,col) in enumerate(zip(names,c)):
    v=d[d.target==k].sort_values('recorded').delta.values
    a.plot(v,[2-i]*2,color='#aebec4',lw=2)
    for j,x in enumerate(v):
        a.scatter(x,2-i,s=65,edgecolor=col,facecolor=col if j else 'white',lw=1.8,zorder=4)
        a.text(x,2-i+(.18 if j else -.25),f'{x:.3f}',ha='center',color=col)
a.set(xlim=(.025,.061),ylim=(-.55,2.55),xlabel='月平均VPDの差（kPa）')
a.set_yticks([2,1,0],['コケシノブ科','マメヅタ','キヨスミヒメワラビ'])
a.set_title('調整前　● 記録あり　○ 未記録',pad=12)
s=pd.concat([pd.read_csv('shared/'+f+'.csv') for f in ['results','matched_results']]).query("scenario=='main' and target=='family'").set_index('plus')
b.axvline(0,color='#65818c',lw=1,ls='--')
for i,k in enumerate(['delta','both','d1','d6']):
    r=s.loc[k];b.plot([r.lo,r.hi],[3-i]*2,c='#527689',lw=2);b.scatter(r.gain,3-i,c=c[0],s=45,zorder=3)
    b.text(r.gain,3-i+.2,f'{r.gain:+.2f}%',ha='center')
b.set_yticks([3,2,1,0],['基本条件','雲の頻度も調整','少雨1時間','少雨6時間'])
b.set(xlim=(-.73,.27),ylim=(-.5,3.6),xlabel='VPD差を加えた対数損失の改善率（%）')
b.set_title('調整後　コケシノブ科の記録予測',pad=12)
fig.text(.046,.105,'左図は同じ地点・時刻帯で雲の少ない日の値に置き換えた場合の差。雲を除いた因果効果は未推定。',fontsize=9)
fig.text(.046,.056,'右図は地形・気象・採集条件を調整。横線は地域区画の再抽出による中央95%範囲。0より右で予測が改善。',fontsize=9)
fig.savefig('shared/comparison.png',dpi=160)
