"""Compare terrain-stratified fractions in July. Run after scripts.lee_strata."""
from scripts.lee_plot import plt,fg,muted,green,purple,copper
import numpy as np
import csv

def build():
    with open('lee/terrain_strata.csv') as f:rows=list(csv.DictReader(f))
    def dat(group,tile):
        return [r for r in rows if r['month']=='7' and r['min_pixels']=='5' and r['tile']==tile and r['terrain']==group]
    def get(a,k='reformation_pct'):return np.array([float(x[k]) for x in a])
    fig,(a,b)=plt.subplots(1,2,figsize=(11.8,6.15))
    fig.subplots_adjust(left=.087,right=.954,top=.696,bottom=.259,wspace=.25)
    fig.text(.053,.91,'K I R I      /      2020年7月1〜7日    •    山地の雲水',color=green,weight='bold',size=10)
    fig.text(.053,.829,'地形条件をそろえても、佐渡北部で再形成の割合が高い',size=20,weight='bold')
    fig.text(.053,.765,'終点が飽和高度以上で液水混合比が0.01 g/kg以上の経路のうち、途中で雲水が消失し再形成した割合',size=10.5,color=muted)
    for tile,label,color in [('N30E130','屋久島',green),('N38E138','佐渡北部',purple)]:
        data=dat('height',tile)
        u=get(data,'cell')*100;v=get(data)
        a.plot(u,v,color=color,marker='o',lw=2.3,ms=7,mec='white')
        a.text(370,30 if tile=='N38E138' else 6,label,color=color,weight='bold',size=12)
    a.set(xlim=(270,930),ylim=(0,40),xticks=u,yticks=np.arange(0,41,10),xlabel='標高帯の下限（m、各100 m幅）',ylabel='再形成の割合（%）')
    u=dat('all','N30E130');v=dat('all','N38E138')
    assert np.array_equal(get(u,'cell'),get(v,'cell'))
    x=get(u);y=get(v);w=get(u,'weight')
    top=max(70,10*np.ceil(max(x.max(),y.max())/10))
    b.plot([0,top],[0,top],ls='--',color='#8ca0a5',lw=1)
    b.scatter(x,y,s=7+8000*w,alpha=.46,c=np.where(y>x,purple,green),edgecolor='none')
    b.scatter(w@x,w@y,s=84,c=copper,ec='white',marker='D',zorder=4)
    b.set(xlim=(-2,top+1),ylim=(-2,top+1),xticks=np.arange(0,top+1,20),yticks=np.arange(0,top+1,20),
          ylabel='佐渡北部（%）',xlabel='屋久島（%）')
    b.text(.965,.255,'地形構成をそろえた平均',ha='right',transform=b.transAxes,weight='bold',size=10,color=copper)
    b.text(.965,.105,f'屋久島   {w@x:.1f}%\n佐渡北部   {w@y:.1f}%',ha='right',transform=b.transAxes,weight='bold',size=11,color=copper)
    a.set_title('標高帯別の比較',loc='left',size=12,color=fg,weight='bold',pad=10)
    b.set_title(f'共通する{len(x)}区分中、{int((y>x).sum())}区分で佐渡北部が高い',loc='left',size=12,color=fg,weight='bold',pad=10)
    for ax in [a,b]:
        ax.grid(axis='y',color='#dce4e3',lw=.8);ax.tick_params(pad=6)
        ax.xaxis.labelpad=8;ax.yaxis.labelpad=7
    fig.text(.053,.105,'右図の各点は標高100 m幅・傾斜5°幅・方位8区分の組み合わせ。両山域に5画素以上ある区分で比較。点の面積は重みを反映。',size=9.7,color=muted)
    fig.text(.053,.055,'再形成は、基準以上の液水が消え、液水ゼロが100 m以上続いた後に再び基準を満たした場合。7日間のモデル試算で、区分は独立ではありません。',size=9.3,color=muted)
    fig.savefig('Kiri_Lee_Comparison.png',dpi=175)
if __name__=='__main__':build()
