"""Aspect-preserving diagnostic plots. Requires Noto Sans CJK for Japanese."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
import rasterio
font=next((f.name for f in font_manager.fontManager.ttflist if 'Noto Sans CJK' in f.name),'sans-serif')
fg='#162e3b';muted='#506875';green='#00766b';copper='#ba5727';purple='#64559c'
plt.rcParams.update({'font.family':font,'text.color':fg,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#ccd8d9',
    'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,'figure.facecolor':'#fbfcfa','axes.facecolor':'#fbfcfa',
    'font.size':10,'axes.unicode_minus':False})

def profiles():
    with open('lee/profiles.csv') as f:rows=list(csv.DictReader(f))
    fig,ax=plt.subplots(2,3,figsize=(13.6,7.35))
    fig.subplots_adjust(left=.082,right=.961,top=.702,bottom=.225,hspace=.27,wspace=.24)
    fig.text(.044,.925,'K I R I      /      屋久島    •    2020年7月の計算例',color=green,weight='bold',size=11)
    fig.text(.044,.844,'尾根を越えた雲水は、どこまで残るか',size=24,weight='bold')
    fig.text(.044,.793,'風上から対象地点への断面。上段は地形に沿う空気の高度、下段はその空気に含まれる液水の変化。',size=11,color=muted)
    names=['pair5_A','first_reform','pair5_B']
    for j,name in enumerate(names):
        data=[r for r in rows if int(r['month'])==7 and r['example']==name]
        d=data[0]
        x,y,lcl,q=[np.array([float(r[k]) for r in data]) for k in ('x_m','h_m','LCL_m','gkg')]
        x/=1000
        a,b=ax[:,j];left=a.get_position().x0
        col=[copper,purple,green][j]
        fig.text(left,.735,['01   尾根を越えて消失','02   谷で消失し、再び形成','03   上り斜面で形成'][j],size=13,weight='bold',color=col)
        a.fill_between(x,0,y-100,color='#dce6e3')
        a.plot(x,y-100,lw=1,color='#8ba5a3')
        a.plot(x,y,lw=2.1,color=col)
        a.axhline(lcl[0],color='#445466',lw=1.1,ls=(0,(4,3)))
        a.set(ylim=(0,1830 if j==0 else 1000),yticks=[0,500,1000,1500] if j==0 else [0,300,600,900])
        a.text(.04,lcl[0]+(52 if j==0 else 38),f'飽和高度 {lcl[0]:,.0f} m',color='#405567',size=9,ha='left',
               bbox=dict(facecolor='#fbfcfa',edgecolor='none',pad=1.2,alpha=.87))
        a.set_xticklabels([])
        b.fill_between(x,0,q,color=col,alpha=.18)
        b.plot(x,q,color=col,lw=2.2)
        b.set(ylim=(0,[.086,.42,1.08][j]),yticks=[[0,.02,.04,.06,.08],[0,.1,.2,.3,.4],[0,.25,.5,.75,1]][j])
        b.yaxis.set_major_formatter(FuncFormatter(lambda v,pos: f'{v:.2f}' if v else '0'))
        for z in [a,b]:
            z.set(xlim=(0,5),xticks=range(6))
            z.grid(axis='y',color='#e1e9e8',lw=.8)
        b.set_xticklabels(['風上','1','2','3','4','5 km'])
        b.get_xticklabels()[0].set_ha('left');b.get_xticklabels()[-1].set_ha('right')
        b.scatter([5],[q[-1]],s=37,color=col,edgecolor='white',zorder=5,clip_on=False)
        if j==0:
            b.annotate('飽和高度を下回り\n約64 mで消失',xy=(2.515,.001),xytext=(3.1,.038),ha='left',color=col,weight='bold',
              arrowprops=dict(arrowstyle='->',color=col,connectionstyle='arc3,rad=-.2'))
        elif j==1:
            b.annotate('液水ゼロの区間\n約277 m',xy=(3.86,.004),xytext=(1.9,.225),ha='center',color=col,weight='bold',
              arrowprops=dict(arrowstyle='->',color=col,connectionstyle='arc3,rad=.13'))
        else:
            b.text(.25,.67,'対象地点で\n0.902 g/kg',color=col,weight='bold',size=11)
        fig.text(left,.149,f"組 {d['pair']}・{d['side']}   /   7月{int(d['utc'][8:10])}日 {d['utc'][11:13]}時 UTC   /   {float(d['speed']):.1f} m/s",size=9.5,color=muted)
    ax[0,0].set_ylabel('標高（m）',labelpad=11)
    ax[1,0].set_ylabel('液水混合比（g/kg）',labelpad=11)
    fig.text(.044,.079,'各列の縦軸の目盛は異なります。灰色の塗りは地形、実線は地上100 mの仮定経路、破線は出発時の空気から求めた飽和高度です。',size=10,color=muted)
    fig.text(.044,.035,'雲粒数を乾燥空気1 kgあたり1億個とした液相モデル。風向・風速は経路上で一定。雲や霧を観測した断面ではありません。',size=10,color=muted)
    fig.savefig('Kiri_Lee_Profiles.png',dpi=165);plt.close(fig)
def maps():
    fields=[('extra_m','飽和高度を下回った後の\n液水の残存距離','m',180,['#e6f0ed','#64bca8','#115263']),
            ('fraction_001','途中のみで飽和し、\n液水が届いた割合','%',30,['#f6ebdb','#ec9850','#9e3920']),
            ('reformed_share','終点で基準を満たし\n途中で再形成した割合','%',60,['#efedf5','#a595ce','#453d7c'])]
    fig,axes=plt.subplots(3,4,figsize=(12.2,8.55))
    fig.subplots_adjust(left=.207,right=.90,top=.811,bottom=.124,hspace=.13,wspace=.055)
    fig.text(.043,.921,'山地の風下で液水が残る場所と、再び形成される場所',size=20,weight='bold')
    fig.text(.043,.867,'2020年2月・7月の各1〜7日 UTC　　風上5 kmから地形に沿って空気が移動する場合の計算値',size=11,color=muted)
    for j,(tile,m,name) in enumerate([('N30E130',2,'屋久島  2月'),('N30E130',7,'屋久島  7月'),('N38E138',2,'佐渡北部  2月'),('N38E138',7,'佐渡北部  7月')]):
        root=Path('lee/layers')/tile/f'2020{m:02d}01-07'
        def read(key):
            with rasterio.open(root/(key+'.tif')) as f:return f.read(1,masked=True)
        for i,(key,label,unit,cap,pal) in enumerate(fields):
            den=read('ridge' if i!=2 else 'net_end001')
            v=read(key)*(1 if i==0 else 100)
            ax=axes[i,j]
            asp=1/np.cos(np.deg2rad(30.35 if j<2 else 38.15))
            ax.imshow(np.ma.array(np.zeros(den.shape),mask=den.mask),cmap=LinearSegmentedColormap.from_list('gray',['#d4dcde']*2),vmin=0,vmax=1,aspect=asp,interpolation='nearest')
            im=ax.imshow(np.ma.masked_where(den<5,v),vmin=0,vmax=cap,cmap=LinearSegmentedColormap.from_list(key,pal),aspect=asp,interpolation='nearest')
            ax.set_axis_off()
            if i==0:ax.set_title(name,fontsize=12,weight='bold',pad=9,color=fg)
            y=.708-i*.234
            if j==0:fig.text(.027,y,label,va='center',size=11,weight='bold',color=pal[2])
            if j==3:
                cb=fig.colorbar(im,cax=fig.add_axes([.91,y-.081,.012,.16]),ticks=np.linspace(0,cap,4),extend='max')
                cb.ax.set_title(unit,fontsize=10);cb.outline.set_visible(False)
    fig.text(.04,.073,'上・中段の分母は途中のみで飽和する時点。下段の分母は終点が飽和高度以上で液水が0.01 g/kg以上の時点。灰色は分母が5未満。',size=9.8,color=muted)
    fig.text(.04,.032,'到達は終点で0.01 g/kg以上、再形成は途中で同じ基準に達し、液水ゼロが100 m以上続いた後に再び到達。佐渡の2月は氷相の影響に注意。',size=9.5,color=muted)
    fig.savefig('Kiri_Lee_Map.png',dpi=165);plt.close(fig)
if __name__=='__main__':
    import sys
    profiles()
    if len(sys.argv)==1:maps()
