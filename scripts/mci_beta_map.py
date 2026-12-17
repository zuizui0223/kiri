import csv
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
def pos(t):
    return 180+int(t[4:])*(1 if t[3]=='E' else -1),89-int(t[1:3])*(1 if t[0]=='N' else -1)
grid=Image.new('RGB',(360,180),'#f1f6f9')
colors=['#00796c','#e69324','#86769d','#c2cdd3']
from PIL import ImageColor
colors=list(map(ImageColor.getrgb,colors))
for t in Path('beta/candidates.txt').read_text().splitlines():
    grid.putpixel(pos(t),colors[3])
for row in csv.DictReader(open('beta/global/screen.csv')):
    i=2 if row['availability']=='not_listed' else int(row['solar_columns']!='complete')
    grid.putpixel(pos(row['tile']),colors[i])
out=Image.new('RGB',(1540,1030),'white')
out.paste(grid.resize((1440,720),0),(50,150))
d=ImageDraw.Draw(out)
def label(x,y,s,n,c='#163242'):
    d.text((x,y),s,font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',n),fill=c)
label(50,18,'Kiri MCI β1    全球の山岳候補と入力データの範囲',44)
label(50,91,'1度タイル単位   ｜   1991–2020年の抽出時刻で、各月に昼と夜がそろうかをERA5の列ごとに判定',25)
for i,(x,s) in enumerate(zip([50,436,825,1180],['全列で昼夜あり  9,634','昼夜に不足あり  1,689','被覆一覧外  5,432','山岳なし  9,720'])):
    d.rectangle((x,903,x+25,928),fill=colors[i])
    label(x+36,893,s,25)
label(50,959,'緑と橙はWorldCoverの一覧に該当。白に近い海色は候補外。色は入力の状況を示し、雲の多さや最終的な有効域は示さない。',21)
out.save('beta/global/coverage.png')
out.resize((770,515)).save('/tmp/map.png')
