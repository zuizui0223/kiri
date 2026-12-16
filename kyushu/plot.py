import numpy as np,pandas as pd,matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#adb6bb','text.color':'#163b4a'})
s=pd.read_csv('results.csv');w=pd.read_csv('weather.csv').query("region=='Kyushu' and cut==0 and threshold==.5")
fig,(a,b)=plt.subplots(1,2,figsize=(11,4.9),gridspec_kw={'width_ratios':[1,1.25]})
fig.subplots_adjust(left=.075,right=.97,bottom=.26,top=.73,wspace=.52)
fig.text(.04,.90,'九州本土  ｜  地表高度の雲とコケシノブ科の記録',fontsize=17,weight='bold')
fig.text(.04,.82,'ERA5  2020年7月    ／    GBIF  シダ4科の記録    ／    0.01度格子・空間ブロック交差検証',fontsize=10)
x=np.arange(2)
for off,k,col,lab in [(-.17,'pred','#cf7934','雲量ゼロを仮定'),(.17,'obs','#148379','雲出現時からの再解析')]:
 a.bar(x+off,w[k],.31,color=col,label=lab)
 for i,h in enumerate(w[k]):a.text(i+off,h+.004,f'{h:.3f}',ha='center')
a.set_xticks(x,[f'{int(r.window)}時間窓\n{int(r.n):,}件' for r in w.itertuples()])
a.set_ylabel('平均VPD（kPa）');a.legend(loc='upper left',fontsize=9,frameon=False);a.set_ylim(0,w.pred.max()*1.55)
a.set_title('気象条件を揃えた比較',pad=12)
b.axvline(0,color='#899ba3',lw=.9)
labels=[]
for i,(sc,k,lab) in enumerate([('MCI','annual','年平均MCI'),('cut0.0_w1','relief','1時間の緩和量'),('cut0.0_w3','relief','3時間の緩和量')]):
 labels.append(lab)
 for off,area,col,label in [(.15,'recent','#7893ae','2011–25年'),(-.15,'main','#135665','1970–2025年')]:
  r=s[(s.area==area)&(s.scenario==sc)&(s.feature==k)]
  if r.empty:continue
  v=r.gain.iloc[0]
  b.barh(2-i+off,v,.25,color=col,label=label if i==0 else None)
  b.annotate(f'{v:+.2f}',(v,2-i+off),xytext=(4 if v>=0 else -4,0),textcoords='offset points',ha='left' if v>=0 else 'right',va='center')
b.set_yticks([2,1,0],labels);b.margins(x=.28);b.set_ylim(-.5,3.3);b.legend(loc='upper left',ncol=2,fontsize=9,frameon=False)
b.set_title('各指標を加えたときの記録予測',pad=12);b.set_xlabel('対数損失の改善率（%）  8設定の中央値')
fig.text(.04,.085,'比較できる地点は指標ごとに異なる。右図の正値は予測の改善を表す。位置精度不明の標本を含む。',fontsize=9)
fig.text(.04,.035,'雲量ゼロは地表高度での条件。3時間窓は出現時からの平均で、雲が3時間続いたとは限らない。',fontsize=9)
fig.savefig('kyushu.png',dpi=170)
