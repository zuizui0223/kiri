import numpy as np,matplotlib.pyplot as plt
from pathlib import Path
import base64,io
fig,axes=plt.subplots(1,2,figsize=(11,5.6),sharey=True)
fig.subplots_adjust(left=.09,right=.9,top=.79,bottom=.18,wspace=.12)
fig.text(.086,.925,'Cloud fraction above fixed mountain locations',fontsize=19,weight='bold',color='#133e44')
fig.text(.086,.86,'2011–2020   /   Circles mark interior maxima. Triangles mark maxima at the upper data limit.',fontsize=11)
for ax,t,title in zip(axes,['N38E138','N30E130'],['North Sado','Yakushima area']):
 d=np.load('columns/'+t+'.npz');h=d['altitude_m'];a=np.average(d['cf'],axis=1,weights=d['area_weight'])
 im=ax.imshow(a.T,aspect='auto',origin='lower',extent=[.5,12.5,375,h[-1]+25],vmin=0,vmax=.33,cmap='YlGnBu',interpolation='nearest')
 ax.set_facecolor('#e9eeef')
 ax.set_title(title,weight='bold',loc='left')
 for i,k in enumerate(a.argmax(axis=1)):
  ax.scatter(i+1,h[k],marker='^' if k==len(h)-1 else 'o',s=45,facecolor='white',edgecolor='#1b3541')
 ax.set(xticks=range(1,13),xlabel='Month',ylim=(375,2000),yticks=range(400,2001,200))
 if t=='N38E138':ax.text(6.5,1610,'No common support above 1,200 m',ha='center',color='#345561')
axes[0].set_ylabel('Model altitude (m)')
fig.colorbar(im,cax=fig.add_axes([.92,.18,.014,.61]))
fig.text(.09,.045,'Anchors at DSM elevations 300–400 m   /   50 m lookup spacing   /   Model cloud fraction, not measured fog probability.',fontsize=9)
fig.savefig('Kiri_Columns.png',dpi=170)
plt.close()
html="""<!doctype html><html lang=ja><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Kiri 山岳の上空</title><style>body{max-width:920px;margin:auto;padding:17px;font:16px/1.7 system-ui;background:#f1f5f4;color:#123943}img{width:100%}details{background:white;padding:12px;margin:7px;border-radius:12px}summary{cursor:pointer}h1{font-size:25px}</style><small>KIRI　/　2011–2020</small><h1>同じ地点で、高さと月を変えて雲量を見る</h1>標高300〜400 mの山腹上空。佐渡北部側5,877画素、屋久島側4,199画素を地域内で面積加重平均しました。各月を開くと断面と、地点ごとの値が分布する範囲を確認できます。<p>青は佐渡北部、橙は屋久島。帯は地点間の10〜90パーセンタイル（画素等重み）で、信頼区間ではありません。雲量は0〜1のモデル値です。</p>"""
for m in range(12):
 fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
 labels=[]
 for t,title,col in [('N38E138','North Sado','#22748d'),('N30E130','Yakushima','#cb631a')]:
  d=np.load('columns/'+t+'.npz');h=d['altitude_m'];x=d['cf'][m];a=np.average(x,axis=0,weights=d['area_weight'])
  ax.fill_betweenx(h,*np.percentile(x,[10,90],axis=0),color=col,alpha=.23)
  ax.plot(a,h,color=col,label=title,linewidth=2)
  k=a.argmax();labels.append(str(h[k])+' m'+('（上端）' if k==len(h)-1 else ''))
 ax.legend();ax.set(xlabel='Model cloud fraction',ylabel='Altitude (m)',xlim=(0,max(.08,ax.get_xlim()[1])),ylim=(350,2000));ax.grid(alpha=.15)
 f=io.BytesIO();fig.savefig(f,format='png',dpi=130);plt.close()
 html+=f'<details><summary>{m+1}月　最大位置　佐渡 {labels[0]} ／ 屋久島 {labels[1]}</summary><img src="data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()+'"></details>'
Path('Kiri_Columns.html').write_text(html+'<p>各月320時点。表示上限は佐渡1,200 m、屋久島1,950 m。上端で最大の月は、さらに高い位置での変化が分かりません。各月で横軸の目盛が変わります。</p></html>')
