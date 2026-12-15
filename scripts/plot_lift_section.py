"""Illustrate the first A-ridge / B-net example in original pair and UTC order."""
from pathlib import Path
import csv
import numpy as np
from scipy.ndimage import map_coordinates
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scripts.verify_mountain_lift import interp
from scripts.mountain_horizon import load_grid
from scripts.mountain_runs import write
from scripts.lift_joint import classify

def build():
    d=dict(np.load("lift/sources_07_5_100.npz"))
    _,joint,_=classify(d)
    j,t=np.argwhere(joint.T)[0]
    p=d["pair"][j*2]
    with open("horizon/pair_check.csv") as fp:
        sites=[s for s in csv.DictReader(fp) if s["retained"]=="1" and int(s["pair"])==p]
    assert len(sites)==2
    part,hour=divmod(int(t),42)
    raw=np.load(f"raw/07_{part}.npz")
    uv=np.load(f"wind/07_{part}.npz")
    instant=str(raw["utc"][hour])[:13]
    g=load_grid("N30E130")
    rows=[]
    jp=any("Noto Sans CJK" in f.name for f in font_manager.fontManager.ttflist)
    if jp:plt.rcParams['font.family']=[next(f.name for f in font_manager.fontManager.ttflist if "Noto Sans CJK" in f.name),'DejaVu Sans']
    fg='#163943';muted='#44616c';colors=['#ad4e22','#02776e']
    fig,axes=plt.subplots(1,2,figsize=(11,5.95),sharey=True)
    fig.subplots_adjust(left=.09,right=.96,top=.68,bottom=.275,wspace=.12)
    def title(x,y,ja,en,sz,c=fg,bold=False):
        fig.text(x,y,ja if jp else en,size=sz,color=c,weight='bold' if bold else 'normal')
    title(.05,.91,'同じ標高でも、風上の地形で飽和に届く場所が変わる','Similar elevation, different terrain upwind',20,fg,True)
    title(.05,.842,f'屋久島　組 {p}　｜　{instant[:10]}　{instant[11:]}時 UTC　｜　地形の上 100 m を空気が進むと仮定した断面',f'Yakushima   /   Pair {p}   /   {instant} UTC   /   Assumed path 100 m above terrain',11,muted)
    for side,(ax,s,color) in enumerate(zip(axes,sites,colors)):
        i=2*j+side
        lon,lat,z=[float(s[k]) for k in ['lon','lat','dsm']]
        u,v=interp(raw['height_gpm'][hour],[uv[k][hour] for k in ['u','v']],list(raw['ids']),lon,lat,z).astype('f4')
        theta=np.arctan2(-float(u),-float(v))
        dist=np.arange(5000,-1,-100)
        alt=map_coordinates(g,[int(s['row'])-dist*np.cos(theta)*1200/111132,
                 int(s['col'])+dist*np.sin(theta)*1200/(111320*np.cos(np.radians(lat)))],order=1)
        assert abs(alt[-1]-alt[0]-d["rise"][t,i])<.001 and abs(alt.max()-alt[0]-d["peak"][t,i])<.001
        D=d['lcl'][t,i];height=alt[0]+100+D
        x=(5000-dist)/1000
        for m,h in zip(dist,alt):
            rows.append(dict(pair=p,utc=instant,side='AB'[side],upwind_m=m,terrain_m=h,path_m=h+100,lcl_alt_m=height,wind_from_deg=np.degrees(theta)%360))
        a=['A    途中の尾根だけで条件を満たす','B    対象地点までの標高差で足りる'][side]
        b=['A    Only the ridge is high enough','B    Enough net rise to the target'][side]
        left=.09+side*.46
        title(left,.75,a,b,13,color,True)
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.6,color='#dce6e9')
        ax.fill_between(x,0,alt,color='#d5e2e0')
        ax.plot(x,alt,color='#638684',lw=1.2)
        ax.plot(x,alt+100,color=color,lw=2.3)
        ax.scatter([0,5],[alt[0]+100,alt[-1]+100],s=47,c=color,edgecolor='white',clip_on=False,zorder=4)
        ax.axhline(height,ls=(0,(4,3)),color='#5b4485',lw=1.5)
        ax.text(.11,height+(60 if not side else 72),('飽和に必要な高度  ' if jp else 'LCL  ')+f'{height:,.0f} m',size=10,
                color='#503d76',bbox=dict(fc='white',ec='none',alpha=.9,pad=1))
        ax.set(xlim=(0,5),ylim=(0,1820),yticks=[0,400,800,1200,1600],xticks=range(6),
               xticklabels=(['風上 5 km','4','3','2','1','対象地点'] if jp else ['5 km upwind','4','3','2','1','Target']))
        ax.get_xticklabels()[0].set_horizontalalignment('left')
        ax.get_xticklabels()[-1].set_horizontalalignment('right')
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['bottom','left']].set_color('#94aeb1')
        ax.tick_params(length=0,pad=7,colors=muted)
        label=['必要な上昇','経路の最大上昇','正味の標高差'] if jp else ['Required','Peak rise','Net rise']
        for k,value in enumerate([D,d['peak'][t,i],d['rise'][t,i]]):
            xpos=left+k*.148
            title(xpos,.162,label[k],label[k],9,muted)
            val=(f'{value:+.0f} m' if k==2 else f'{value:.0f} m').replace('-','−')
            title(xpos,.103,val,val,13,color if k==side+1 else fg,True)
    axes[0].set_ylabel('標高（m）' if jp else 'Elevation (m)',color=muted)
    title(.05,.026,'塗りは地形、実線は仮定した経路、破線は出発時の空気が飽和する高度の推定値。実際の風や雲の経路は未確認。','Shading = terrain. Colored lines = assumed path. Dashed lines = estimated liquid saturation height. Model example.',9,muted)
    fig.savefig('Kiri_Lift_Section.png',dpi=180)
    write('lift/section.csv',rows)
if __name__=='__main__':build()
