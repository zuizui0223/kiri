"""Run with the extracted RealFog Japan v1.0 folder as the argument."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from PIL import Image,ImageDraw,ImageFont
from matplotlib.colors import LinearSegmentedColormap
root=Path(sys.argv[1])
stats=pd.read_csv(root/'comparison.csv')
im=Image.new('RGB',(2160,1270),'white')
draw=ImageDraw.Draw(im)
navy='#10334a'
def label(x,y,txt,size,bold=False,color=navy,anchor='lm'):
    weight='Bold' if bold else 'Regular'
    f=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc',size)
    draw.text((x,y),txt,font=f,anchor=anchor,fill=color)
cmap=LinearSegmentedColormap.from_list('fog',['#dae8ec','#88d9c6','#36afa6','#107597','#224081','#411659'])
label(56,64,'日本の霧頻度  |  季節と時刻による違い',49,True)
label(56,126,'Kiri RealFog Japan v1.0   /   1991–2020年   /   日本時間   /   日本補正あり',27)
bar=(cmap(np.linspace(0,1,600))[:,:3]*255).astype('uint8')
im.paste(Image.fromarray(np.tile(bar[None,:,:],(22,1,1))),(1470,65))
for i,v in enumerate(['0','6','12','18','24','30%以上']):label(1470+120*i,111,v,24,False,navy,'mm')
for b,h in enumerate([3,9,12,15,18,21]):label(355+b*320,204,f'{h:02}時',36,True,navy,'mm')
for w,(season,tag) in enumerate([('may-oct','5〜10月'),('nov-apr','11〜4月')]):
    y=249+455*w
    label(103,y+161,tag,33,True,navy,'mm')
    label(103,y+380,'全国平均',26,False,navy,'mm')
    with rasterio.open(root/f'RealFog_Japan_{season}_corrected_500m.tif') as src:
        for b,h in enumerate([3,9,12,15,18,21]):
            a=src.read(b+1)
            good=a!=65535
            assert good.sum()==1532282 and src.descriptions[b]==f'{h:02} JST'
            p=a[good].mean()/100
            ref=stats.query("season==@season and elevation_m=='all' and hour_jst==@h").iloc[0]
            assert abs(ref.corrected_pct-p)<.0001
            def pool(v):return v.reshape(550,8,625,8).sum((1,3))
            n=pool(good)
            q=pool(np.where(good,a,0))/np.maximum(n,1)/3000
            rgb=(cmap(q)[:,:,:3]*255).astype('uint8')
            rgb[n==0]=[247,249,250]
            x=355+b*320
            im.paste(Image.fromarray(rgb).resize((312,333),Image.Resampling.LANCZOS),(x-156,y))
            label(x,y+380,f'{p:.2f}%',35,True,'#11677a','mm')
draw.line((55,1152,2105,1152),fill='#adc3cc',width=2)
label(55,1192,'地上視程1 km未満の霧の推定頻度。全国平均は各季節・時刻の有効画素を等重みで集計。各季節90標本日。',27)
label(55,1235,'図は約500 m格子を8×8画素ずつ平均して表示。海域・欠測は背景色。   © zuizui0223   /   ERA5 · Copernicus DEM · NOAA ISD · Natural Earth',23)
im.quantize(192,dither=Image.Dither.NONE).save('realfog-japan.png',optimize=True)
