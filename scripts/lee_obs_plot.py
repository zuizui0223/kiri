"""Japanese summary from committed station-level fog comparisons."""
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def draw(root=Path('lee_obs')):
    s=pd.read_csv(root/'common_rotations.csv')
    w=s.query("support=='weather_intersection' and distance_m==5000").set_index('match')
    a,b=[pd.read_csv(d/'sites.csv',dtype={'station':str}) for d in [root/'repeat2021',root]]
    shared=a.merge(b,on=['station','target','subset'],suffixes=('_21','_23'),validate='1:1')
    q=shared.query("subset=='relief300' and target=='current' and auc_eligible_21==1 and auc_eligible_23==1")
    k=pd.read_csv(root/'common_skills.csv')
    delta=k.query("subset=='relief300' and target=='current' and metric=='auc'").set_index('before')
    assert (w.stations==15).all() and len(q)==7 and delta.loc['static','both_positive']==7
    font=next(t.name for t in font_manager.fontManager.ttflist if 'Noto Sans CJK' in t.name)
    ink='#16393e';soft='#50656b';teal='#00786b';purple='#644997';bg='#fafbf8';neutral='#526a78'
    plt.rcParams.update({'font.family':font,'font.size':11,'text.color':ink,'axes.labelcolor':soft,
         'xtick.color':soft,'ytick.color':ink,'xtick.major.size':0,'ytick.major.size':0,
         'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,
         'axes.spines.right':False,'axes.facecolor':bg,'figure.facecolor':bg})
    fig=plt.figure(figsize=(11.8,8.5))
    def txt(x,y,label,size=11,color=ink,bold=False,ha='left'):
        fig.text(x,y,label,ha=ha,fontsize=size,color=color,weight='bold' if bold else 'normal')
    txt(.05,.947,'K I R I      /      高標高の観測所      2021 ・ 2023年      NOAA ISD  ×  Copernicus GLO-90',10,teal,True)
    txt(.05,.883,'霧のある時、風はより低い地形から吹いてくるか',22,ink,True)
    txt(.05,.831,'A    風上 5 km から観測所までの標高差を、霧ありと霧なしで比較',14,ink,True)
    txt(.05,.788,'同じ15地点の2年平均。右ほど霧のある時に風上の地形が低い。点は地点平均、線は地点再標本化の95%区間。',10,soft)
    ax=fig.add_axes([.285,.604,.464,.153])
    ax.set(xlim=(-20,80),ylim=(-.48,1.5),xticks=np.arange(-20,81,20),yticks=[1,0],
           yticklabels=['月・時間帯をそろえる','さらに気温・露点差・風速もそろえる'])
    ax.tick_params(axis='y',pad=13,labelsize=10.6)
    ax.grid(axis='x',color='#d7e1df',lw=.75)
    ax.axvline(0,color=neutral,lw=1.3)
    for i,(key,col) in enumerate([('calendar',teal),('weather',purple)]):
        r=w.loc[key]
        ax.plot([r.boot_lo_m,r.boot_hi_m],[1-i]*2,lw=3.6,color=col,solid_capstyle='round')
        ax.plot(r.mean_m,1-i,'o',ms=12,color=col,mec=bg,mew=1.5)
        txt(.78,.708-.077*i,f'{r.mean_m:+.1f} m',14,col,True)
        txt(.78,.684-.077*i,f'{r.boot_lo_m:+.1f} 〜 {r.boot_hi_m:+.1f} m'.replace('-','−'),9.8,soft)
    txt(.516,.542,'風上地点の標高（霧なし − 霧あり、m）',10,soft,False,'center')
    fig.add_artist(Line2D([.05,.95],[.511,.511],lw=.9,color='#ccdad7'))
    txt(.05,.458,'B    起伏が大きい共通7地点で、風上の地形を使うと霧を見分けやすくなるか',14,ink,True)
    txt(.05,.417,'地点別AUCの平均。2019年の別地点で学習し、各年の観測記録と照合。高いほど同じ地点の霧ありと霧なしをよく区別できる。',10,soft)
    cols=['weather','static','ordered','opposite']
    for j,yr in enumerate(['21','23']):
        left=.258+.374*j
        a=fig.add_axes([left,.129,.293,.218])
        txt(left,.363,'20'+yr+'年',12,ink,True)
        a.set(ylim=(-.5,3.5),xlim=(.84,.958),xticks=[.84,.87,.90,.93,.96],yticks=range(4))
        a.set_yticklabels(['反対方向の断面','風上の断面','周囲の起伏・相対標高','気象・時刻・標高'] if j==0 else ['']*4)
        a.tick_params(axis='y',pad=10,labelsize=11)
        a.grid(axis='x',color='#dde4e3')
        for i,m in enumerate(cols):
            v=q[m+'_auc_'+yr].mean()
            c=[neutral,neutral,teal,purple][i]
            a.plot([.84,v],[3-i,3-i],lw=1.6,color=c,alpha=.55)
            a.plot(v,3-i,'o',color=c,ms=9)
            a.text(v+.004,3-i,f'{v:.3f}',va='center',color=c,weight='bold',size=10)
    txt(.05,.058,'B の2行目は1行目に周囲の地形を追加。3・4行目は2行目に風上またはその反対側の5 km断面を追加した。',10,soft)
    txt(.05,.025,'標高1,500 m以上、風速1 m/s以上。B は周囲の標高の90–10百分位差が300 m以上。空気の上昇は直接測っていない。',9.6,soft)
    Path('docs/assets').mkdir(exist_ok=True,parents=True)
    fig.savefig('docs/assets/Kiri_Observed_Fog.png',dpi=165)

if __name__=='__main__':
    draw()
