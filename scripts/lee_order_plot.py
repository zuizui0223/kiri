"""Plot the Sado SW counterfactual pair and frequencies among all matched pairs."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

def read(stem):
    with (Path('lee_cross')/('order_'+stem+'.csv')).open() as f:
        return list(csv.DictReader(f))


def draw():
    example = [v for v in read('profiles') if v['tile']=='N38E138' and float(v['upwind_deg'])==225]
    main = next(r for r in read('summary') if r['tile']==r['lcl_m']=='all' and r['gap_m']=='100')
    def col(k):
        return np.array([float(v[k]) for v in example])
    x=col('x_m')/1000
    assert np.allclose(x,np.arange(51)/10)
    np.testing.assert_array_equal(np.sort(col('orig_m')),np.sort(col('rev_m')))
    font=next(f.name for f in font_manager.fontManager.ttflist if 'Noto Sans CJK' in f.name)
    bg='#f9faf7';ink='#163c42';soft='#4d676a';green='#007768';purple='#624b91';gold='#ac6219'
    plt.rcParams.update({'font.family':font,'font.size':10,'text.color':ink,'xtick.color':soft,
        'ytick.color':soft,'xtick.major.size':0,'ytick.major.size':0,
        'axes.labelcolor':soft,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.spines.bottom':False,'axes.facecolor':bg,'figure.facecolor':bg})
    fig=plt.figure(figsize=(12,8.55))
    def label(x,y,text,size=11,c=ink,b=False,ha='left'):
        fig.text(x,y,text,color=c,size=size,weight='bold' if b else 'normal',ha=ha)
    label(.047,.951,'K I R I      /      山岳の雲水      佐渡北部  ・  南西風 10 m/s  ・  飽和までの上昇量 300 m',10,green,True)
    label(.047,.893,'風上の地形の一部を逆順にすると、雲水はどう変わるか',21,ink,True)
    label(.047,.845,'両方の経路で、空気は飽和高度を上向きに2回通過する。色を付けた区間だけ、尾根と谷の順序を変えた。',11,soft)
    for j,(tag,color) in enumerate([('orig',green),('rev',purple)]):
        l=.09+j*.466
        gap=col(tag+'_gap_m')[0]
        h=col(tag+'_m')+100
        sat=col('saturation_m')[0]+100
        assert ((h[:-1]<sat)&(h[1:]>=sat)).sum()==2
        q=col(tag+'_gkg')
        label(l,.781,['元の順序　尾根から谷へ','区間を反転　谷から尾根へ'][j],14,color,True)
        for lower in [False,True]:
            ax=fig.add_axes([l,.328 if lower else .538,.393,.151 if lower else .207])
            ax.set(xlim=(0,5),xticks=range(6))
            ax.axvspan(col('start_m')[0]/1000,col('stop_m')[0]/1000,color=color,alpha=.068,lw=0)
            ax.grid(axis='y',color='#d5dfdb',lw=.65)
            ax.set_axisbelow(True)
            if lower:
                ax.set(ylim=(-.016,.61),yticks=[0,.2,.4,.6],xlabel='風上の出発点からの距離（km）')
                ax.fill_between(x,0,q,color=color,alpha=.22)
                ax.plot(x,q,c=color,lw=2)
                ax.scatter(x,q,s=7,c=color)
                if not j:ax.set_ylabel('液水混合比（g/kg）',labelpad=8)
                label(l,.489,'液水が消えた最長区間　{:,.0f} m'.format(gap),11,color,True)
            else:
                ax.set(ylim=(400,1100),yticks=[400,600,800,1000],xticklabels=[])
                if not j:ax.set_ylabel('空気の高度（m）',labelpad=6)
                ax.plot(x,h,color=color,lw=2.5)
                ax.axhline(sat,color=gold,ls='--',lw=1.2)
                ax.text(.01,sat+25,'飽和高度',color=gold,size=9)
        label(l,.225,['雲水が消え、再びできる','雲水が残り続ける'][j],13,color,True)
    fig.add_artist(plt.Line2D([.047,.955],[.19,.19],color='#c3d5d0',lw=1))
    label(.047,.146,'2山域・16風向・3湿度条件の合計',11,ink,True)
    label(.047,.1,'両方の順序で終点条件を満たした {:,} 組のうち、再形成の有無が変わったのは {:,} 組（{:.2f}%）。'.format(
        int(main['both_end']),int(main['both_switch']),float(main['switch_both_pct'])),13,ink,True)
    label(.047,.055,'図は変化した組の一例。地上100 mの経路を仮定したモデル計算で、液水の線は100 mごとの値を結んだ。区間長は積分時の値を使用。',9.8,soft)
    Path('docs/assets').mkdir(exist_ok=True,parents=True)
    fig.savefig('docs/assets/Kiri_Lee_Order.png',dpi=180)

if __name__=='__main__':
    draw()
