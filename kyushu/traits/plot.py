import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
plt.rcParams.update({'font.family':FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#adb6bb','text.color':'#163b4a'})
t=pd.read_csv('traits/screen.csv')
fig,(a,b)=plt.subplots(1,2,figsize=(11,5),gridspec_kw={'width_ratios':[1,1.1]})
fig.subplots_adjust(left=.135,right=.96,bottom=.25,top=.72,wspace=.36)
fig.text(.05,.90,'九州本土  ｜  乾燥が最も強い月の雲中指数はどのシダに役立つか',fontsize=16,weight='bold')
fig.text(.05,.81,'1991–2020年の月別平年値    ／    0.5度の空間区画ごとに検証    ／    右方向・上方向が予測の改善',fontsize=10)
a.axvline(0,c='#999999',lw=.8);b.axhline(0,c='#999999',lw=.8)
for i,f in enumerate(['Aspleniaceae','Polypodiaceae','Dryopteridaceae','Hymenophyllaceae']):
 q=t[(t.family==f)&~t.taxon.isin(['Vandenboschia quelpaertensis','Dryopteris maximowicziana'])];a.scatter(q.peak,i+np.random.default_rng(i).uniform(-.2,.2,len(q)),c='#7398a5',s=23)
for sp,name,c,i in [('Vandenboschia quelpaertensis','セイタカホラゴケ（雑種）','#bb5728',3),('Dryopteris maximowicziana','キヨスミヒメワラビ','#006857',2)]:
 r=t[t.taxon==sp].iloc[0]
 a.scatter(r.peak,i,c=c,s=56)
 x=np.arange(-5,7);y=[r['shift'+str(j%12)] if j else r.peak for j in x]
 b.plot(x,y,marker='o',label=name,color=c,ms=4)
a.set_yticks(range(4),['チャセンシダ科 6','ウラボシ科 15','オシダ科 40','コケシノブ科 7'])
a.set_xlabel('対数損失の改善率（%）');a.set_title('VPD最大月のMCIを加えた結果')
b.set_xlabel('VPD最大月からのずれ（月）');b.set_ylabel('対数損失の改善率（%）');b.set_xticks(x);b.set_title('改善率上位2分類群の月別比較')
fig.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,.087))
fig.text(.05,.045,'気象・地形・採集条件を含む基準に、MCIと二乗項、VPDとの交互作用を追加。右図は同じデータで選んだ候補の探索結果。',fontsize=9)
fig.savefig('traits/screen.png',dpi=150)
