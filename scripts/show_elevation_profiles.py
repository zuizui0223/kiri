from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.colors as colors
root=Path('elevation')
rows=[x for x in csv.DictReader((root/'profiles.csv').open()) if x['domain']=='main' and x['step_m']=='100' and x['shift_m']=='0' and int(x['pixels'])>=100]
tiles=['N38E138','N30E130']
months=['monthly_model_cloud_fraction_%02d'%i for i in range(1,13)]
fig,axes=plt.subplots(1,2,figsize=(12,6.4),sharey=True)
fig.subplots_adjust(left=.08,right=.91,top=.80,bottom=.19,wspace=.09)
fig.suptitle('Where does model cloud fraction peak?',x=.08,y=.965,ha='left',size=20,weight='bold',color='#153e45')
fig.text(.08,.875,'2011–2020   /   Monthly averages on mountain surfaces   /   White circles mark the highest mean in each month',size=11)
html="""<!doctype html><html lang=ja><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Kiri｜雲量と標高</title><style>body{font:16px/1.7 system-ui;color:#113944;background:#f2f6f4;max-width:950px;margin:auto;padding:15px}article,details{background:white;padding:16px;border-radius:14px;margin:10px 0}summary{cursor:pointer}table{border-spacing:2px;width:100%;font-size:13px;text-align:center}td{padding:4px}div{overflow:auto}b{color:#086966}h1{font-size:26px}small{color:#466265}th{white-space:nowrap}</style><small>KIRI　 /　 2011–2020　 /　 モデル雲量</small><h1>山のどの高さで雲量が大きいか</h1>
<article>屋久島側では2月の最大は1,500〜1,600 m、6月は700〜800 m。佐渡側は多くの月で比較範囲の最上段が最大です。<p>数値はDSM表面でのモデル雲量（0〜1）。色が濃いほど大きく、枠は月の最大。100画素以上ある100 m帯を表示。高さは区間の下端です。横にスクロールできます。</p></article>"""
for ax,t,title,jp in zip(axes,tiles,['North Sado','Yakushima area'],['佐渡北部側','屋久島側']):
 d=[r for r in rows if r['tile']==t]
 a=np.array([[float(r[k]) for k in months] for r in d])
 y=np.array([int(r['lo_m']) for r in d])
 assert np.all(np.diff(y)==100)
 im=ax.imshow(a,origin='lower',aspect='auto',extent=(.5,12.5,y[0],y[-1]+100),cmap='YlGnBu',vmin=0,vmax=.34)
 ax.scatter(np.arange(1,13),y[a.argmax(axis=0)]+50,s=45,color='white',edgecolors='#172e39',linewidth=1)
 ax.set(xticks=range(1,13),xlabel='Month',ylim=(300,1800),yticks=range(300,1801,200))
 ax.set_facecolor('#e8eeec')
 ax.set_title(title+'   /   '+t,loc='left',weight='bold',fontsize=12)
 if t==tiles[0]:ax.text(6.5,1430,'Above the supported range',ha='center',color='#547275')
 html+=f'<h2>{jp}　{t}</h2><article><div><table><tr><th>標高 m'+''.join(f'<th>{i}月' for i in range(1,13))+'</tr>'
 for i in reversed(range(len(y))):
  html+=f'<tr><th>{y[i]}'
  for j,v in enumerate(a[i]):
   bg=colors.to_hex(im.cmap(im.norm(v)))
   text='white' if v>.17 else '#0e2531'
   border='outline:2px solid #dc601b;outline-offset:-2px' if a[:,j].argmax()==i else ''
   html+=f'<td style="background:{bg};color:{text};{border}">{v:.4f}</td>'
  html+='</tr>'
 html+='</table></div></article><details><summary>年平均・昼・夜・面積を比較する</summary><div><table><tr><th>標高 m<th>年間<th>昼<th>夜<th>夜−昼<th>面積 km²</tr>'
 for r in reversed(d):
  html+=f"<tr><th>{r['lo_m']}"+''.join(f'<td>{float(r[k]):.5f}' for k in list(r)[9:13])+f"<td>{float(r['area_km2']):.2f}</tr>"
 html+='</table></div></details>'
axes[0].set_ylabel('DSM elevation (m)')
fig.colorbar(im,cax=fig.add_axes([.93,.19,.013,.61]))
fig.text(.08,.055,'100 m bands with ≥100 pixels in each largest connected mountain area. Grey indicates excluded elevations. Values are model diagnostics.',size=9)
fig.savefig('Kiri_Elevation.png',dpi=160)
html+='<article>各タイルの最大の連結山岳域を対象に、画素面積で加重。月ごとに320時点を集計。頂上付近で対象画素数が少ない帯は除外しており、最上段で最大になったときはさらに上での変化が分かりません。雲量の値を観測霧確率や霧時間には換算できません。</article></html>'
Path('Kiri_Elevation.html').write_text(html)
