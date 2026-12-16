"""Render the two precomputed block-resampling comparisons as SVG."""
from pathlib import Path
import csv

root=Path(__file__).resolve().parent
with (root/'diel.csv').open() as f:
    data={(r['family'],r['model']):r for r in csv.DictReader(f)
          if r['alt']=='750' and r['scenario']=='single' and r['ref']=='base'}
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="695" viewBox="0 0 940 695">',
     '<rect width="940" height="695" fill="#fafbf8"/>',
     '<g font-family="sans-serif" fill="#183844">']
def label(x,y,t,size=16,weight=400,anchor='start',color='#183844'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{t}</text>')
def line(x,y,x2,y2,color,width=1):
    svg.append(f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')
def px(v):return 490+103*v
label(42,39,'KIRI     /     九州本土    ≥ 750 m     ·     1991–2020 年の雲中指数',15,700,color='#00766c')
label(42,82,'雲中指数を加えるとシダの記録を予測しやすくなるか',26,700)
label(42,116,'対数損失の改善率（%）。右ほど改善。線は地理区画を再抽出した中央95%の範囲。',16)
focal='Hymenophyllaceae'
panels=[(158,'A   コケシノブ科の記録を予測した場合（255 格子）',
         [(focal,k,n) for k,n in [('day','日中'),('night','夜間'),('mean_dn','昼夜の平均'),('contrast','昼 − 夜'),('dry_day','高VPDの3か月・日中')]]),
        (418,'B   昼夜差を加えた場合の科別比較',
         [(f,'contrast',n+'   n = '+data[f,'contrast']['n']) for f,n in [(focal,'コケシノブ科'),('Polypodiaceae','ウラボシ科'),('Aspleniaceae','チャセンシダ科'),('Dryopteridaceae','オシダ科')]])]
for y,title,items in panels:
    label(42,y,title,19,700)
    for z in range(-2,4):
        line(px(z),y+20,px(z),y+39*len(items)+11,'#738c92' if not z else '#dce5e4',1.7 if not z else 1)
        label(px(z),y+39*len(items)+30,str(z),13,400,'middle')
    for i,(family,k,n) in enumerate(items):
        yy=y+35+i*39
        d=data[family,k]
        lo,hi,g=[float(d[c]) for c in ['low','high','gain']]
        col='#00776c' if k=='contrast' and family==focal else '#506b80'
        label(43,yy+5,n,16)
        line(px(lo),yy,px(hi),yy,col,3)
        svg.append(f'<circle cx="{px(g)}" cy="{yy}" r="7" fill="{col}" stroke="white" stroke-width="2"/>')
        label(891,yy+5,f'{g:+.2f}%',16,700,'end',col)
label(42,651,'各科を除く3科の記録から格子を選定。科別に対象格子が異なる。',14)
label(42,675,'基準モデルは地形・位置・記録努力・気温・降水量・飽差。AとBのコケシノブ科の昼夜差は同じ推定値。',14)
(root/'diel.svg').write_text('\n'.join(svg+['</g></svg>'])+'\n')
