"""Japanese summary of two July weeks and a controlled 48-scenario contrast."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm

def read(key):
    with open(Path('lee_cross')/(key+'.csv')) as f:return list(csv.DictReader(f))
def plot():
    roots=[f.name for f in font_manager.fontManager.ttflist if 'Noto Sans CJK' in f.name]
    if not roots:raise RuntimeError('Install Noto Sans CJK before rendering the Japanese figure.')
    ink='#173740';muted='#4f666e';purple='#654b98';green='#007568';bg='#f9fbf9'
    plt.rcParams.update({'font.family':roots[0],'font.size':10,'text.color':ink,'xtick.color':muted,'ytick.color':muted,
        'xtick.major.size':0,'ytick.major.size':0,'axes.labelcolor':muted,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.spines.bottom':False,'axes.facecolor':bg,'figure.facecolor':bg})
    fig=plt.figure(figsize=(12.6,8.1))
    def label(x,y,s,sz,clr=ink,bold=False,align='left'):
        fig.text(x,y,s,ha=align,size=sz,color=clr,weight='bold' if bold else 'normal')
    label(.05,.938,'K I R I     /     山岳の雲水　　屋久島と佐渡北部　　標高 300 m 以上 1,000 m 未満',10,green,True)
    label(.05,.866,'7月第1週の再形成割合は両年とも佐渡北部で高く、風向によっては逆転する',18,ink,True)
    label(.05,.809,'A　ERA5の毎時気象を使った計算',13,ink,True)
    label(.95,.81,'●  佐渡北部',11,purple,True,'right')
    label(.84,.81,'●  屋久島',11,green,True,'right')
    results=read('year_contrast')
    for i,y in enumerate(['2020','2021']):
        left=.087+i*.47
        a=fig.add_axes([left,.533,.385,.197])
        r=[v for v in results if v['year']==y and v['period']=='day']
        week=next(v for v in results if v['year']==y and v['period']=='week' and v['min_pixels']=='5')
        label(left,.764,y+'年 7月',11,ink,True)
        label(left+.385,.764,'週全体　屋久島 {:.1f}%   /   佐渡北部 {:.1f}%'.format(float(week['ref_yaku_pct']),float(week['ref_sado_pct'])),10,muted,True,'right')
        for k,col in [('ref_yaku_pct',green),('ref_sado_pct',purple)]:
            a.plot(range(1,8),[float(v[k]) for v in r],lw=2,marker='o',mec='white',ms=7,color=col)
        a.set(xlim=(.7,7.3),ylim=(0,50),xticks=range(1,8),xticklabels=[str(n)+'日' for n in range(1,8)],yticks=np.arange(0,51,10))
        a.grid(axis='y',lw=.6,color='#d5dfdf')
        if i==0:a.set_ylabel('再形成割合（%）',labelpad=7)
        else:
            a.annotate('この日は屋久島が高い',xy=(1.0,float(r[0]['ref_sado_pct'])),xytext=(1.3,36.),color=muted,fontsize=9,
                       arrowprops=dict(arrowstyle='->',color=muted,connectionstyle='arc3,rad=.25'))
    label(.05,.443,'B　両山域に同じ風と出発時の空気を与えた計算',13,ink,True)
    label(.05,.39,'再形成割合の差（佐渡北部 − 屋久島、ポイント）　　紫は佐渡北部、緑は屋久島で高いことを示します。',10,muted)
    rows=read('common_forcing')
    dirs=['北','北北東','北東','東北東','東','東南東','南東','南南東','南','南南西','南西','西南西','西','西北西','北西','北北西']
    lookup={(int(v['lcl_m']),float(v['upwind_deg'])):float(v['delta_reformed_shared_end_pp']) for v in rows}
    assert len(lookup)==len(rows)==48
    data=np.array([[lookup[h,22.5*j] for j in range(16)] for h in [100,300,500]])
    assert data.shape==(3,16)
    cm=LinearSegmentedColormap.from_list('diff',['#006659','#a8d9cb','#f0f2ef','#bfaedb','#4d3384'])
    a=fig.add_axes([.126,.193,.829,.142])
    a.imshow(data,aspect='auto',cmap=cm,norm=TwoSlopeNorm(0,vmin=-50,vmax=50))
    for i,j in np.ndindex(data.shape):
        u=data[i,j]
        a.text(j,i,f'{u:+.1f}'.replace('-','−'),va='center',ha='center',size=8.6,
            color='white' if abs(u)>31 else ink,weight='bold')
    a.set(xticks=range(16),xticklabels=dirs,yticks=range(3),yticklabels=['100 m','300 m','500 m'])
    a.xaxis.tick_top();a.tick_params(labelsize=9,pad=5)
    a.set_xticks(np.arange(-.5,16,1),minor=True);a.set_yticks(np.arange(-.5,3,1),minor=True)
    a.tick_params(which='minor',length=0);a.grid(which='minor',color=bg,lw=2)
    label(.123,.348,'必要上昇量',9,muted,True,'right')
    label(.05,.129,'地形区分の構成をそろえ、終点が飽和高度以上かつ液水が0.01 g/kg以上の経路を比較。途中で一度この基準に達した液水が消え、',9.6,muted)
    label(.05,.092,'液水ゼロの区間が100 m以上続いた後に再び形成した経路を数えました。Bの列は風が吹いてくる方位、行は出発時に飽和まで必要な上昇量です。',9.6,muted)
    label(.05,.045,'Aは各年7月1〜7日 UTC。A・Bともに風上5 km・地上100 mのモデル試算です。雲や霧の現地観測による確認は含みません。',9.5,muted)
    Path('docs/assets').mkdir(exist_ok=True,parents=True)
    fig.savefig('docs/assets/Kiri_Lee_Years.png',dpi=175)
if __name__=='__main__':plot()
