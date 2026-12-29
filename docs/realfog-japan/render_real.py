"""Run with the extracted RealFog Japan v1.1 folder followed by fog or fog_without_rain."""
import sys
from pathlib import Path
import numpy as np

import rasterio
from PIL import Image,ImageDraw,ImageFont
from matplotlib.colors import LinearSegmentedColormap
root=Path(sys.argv[1])
name=sys.argv[2]
assert name in ('fog','fog_without_rain')
title='霧の頻度' if name=='fog' else '雨のない霧の頻度'
im=Image.new('RGB',(2800,1270),'white')
draw=ImageDraw.Draw(im)
navy='#10334a'
def label(x,y,txt,size,bold=False,color=navy,anchor='lm'):
    weight='Bold' if bold else 'Regular'
    f=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc',size)
    draw.text((x,y),txt,font=f,anchor=anchor,fill=color)
cmap=LinearSegmentedColormap.from_list('fog',['#dae8ec','#88d9c6','#36afa6','#107597','#224081','#411659'])
label(56,64,'日本の山地  |  '+title,49,True)
label(56,126,'Kiri RealFog Japan v1.1   /   1991–2020年   /   日本時間   /   標高600 m以上',27)
bar=(cmap(np.linspace(0,1,600))[:,:3]*255).astype('uint8')
im.paste(Image.fromarray(np.tile(bar[None,:,:],(22,1,1))),(2110,65))
for i,v in enumerate(['0','10','20','30','40','50%以上']):label(2110+120*i,111,v,24,False,navy,'mm')
for b,h in enumerate(range(0,24,3)):label(355+b*320,204,f'{h:02}時',36,True,navy,'mm')
for w,(season,tag) in enumerate([('may-oct','5〜10月'),('nov-apr','11〜4月')]):
    y=249+455*w
    label(103,y+161,tag,33,True,navy,'mm')
    label(103,y+380,'山地平均',26,False,navy,'mm')
    with rasterio.open(root/f'RealFog_Japan_v1.1_{name}_by_hour_{season}.tif') as src:
        for b,h in enumerate(range(0,24,3)):
            a=src.read(b+1)
            good=a!=65535
            assert good.sum()==344609 and src.descriptions[b]==f'{h:02} JST'
            p=a[good].mean()/100
            print(name,season,h,round(p,3))
            def pool(v):return v.reshape(550,8,625,8).sum((1,3))
            n=pool(good)
            q=pool(np.where(good,a,0))/np.maximum(n,1)/5000
            rgb=(cmap(q)[:,:,:3]*255).astype('uint8')
            rgb[n==0]=[247,249,250]
            x=355+b*320
            im.paste(Image.fromarray(rgb).resize((312,333),Image.Resampling.LANCZOS),(x-156,y))
            label(x,y+380,f'{p:.2f}%',35,True,'#11677a','mm')
draw.line((55,1152,2745,1152),fill='#adc3cc',width=2)
label(55,1192,'地上視程1 km未満の霧を対象に推定。山地平均は標高600 m以上の344,609画素の単純平均。600 m未満は対象外。',27)
label(55,1235,'図は約500 m格子を8×8画素ずつ平均して表示。海域・欠測は背景色。   © zuizui0223   /   ERA5 · Copernicus DEM · NOAA ISD · Natural Earth',23)
im.quantize(192,dither=Image.Dither.NONE).save(name+'.png',optimize=True)
