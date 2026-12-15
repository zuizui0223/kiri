"""Self-contained Japanese browser for the matched pairs, no network or JS."""
from pathlib import Path
import csv,numpy as np
def timeline(a,index):
    eligible=a['clear'][:,index]&a['clear'][:,index+1]
    result=['<svg viewBox="0 0 728 68" width="100%" role="img" aria-label="UTC毎時の判定。上段A、下段B">']
    for j in range(7):
        start=28+j*100
        result.append(f'<text x="{start+43}" y="14">{j+1}日</text>')
        for n,side in enumerate(['A','B']):
            if j==0:result.append(f'<text x="4" y="{35+23*n}">{side}</text>')
            for k in range(24):
                t=24*j+k
                color='#eef2f5' if not eligible[t] else ('#087769' if a['net'][t,index+n] else '#d2642b' if a['ridge'][t,index+n] else '#a7bbc9')
                result.append(f'<rect x="{start+4*k}" y="{20+n*23}" width="4" height="20" fill="{color}"/>')
    return ''.join(result)+'</svg>'
def build():
    with open('lift/field_pairs.csv') as f:
        rows={(int(x['pair']),int(x['month'])):x for x in csv.DictReader(f)}
    data={m:dict(np.load(f'lift/sources_{m:02d}_5_100.npz')) for m in (2,7)}
    assert np.array_equal(data[2]['pair'],data[7]['pair'])
    html=['''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>屋久島の風上地形と凝結条件</title><style>
body{background:#f3f6f7;max-width:920px;margin:auto;padding:18px;font:15px/1.65 system-ui;color:#133845}
h1{font-size:clamp(21px,4vw,32px);line-height:1.4;margin:8px 0}small{color:#24625d;font-weight:700;letter-spacing:.06em}details{border:1px solid #dae5e6;background:white;padding:12px;margin:10px 0;border-radius:10px}summary{cursor:pointer;font-weight:650}svg{font:13px sans-serif;fill:#244d52;min-width:595px}div{overflow:auto}table{width:100%;text-align:right;white-space:nowrap;font-size:14px;border-collapse:collapse}th,td{padding:5px;border-bottom:1px solid #eee}i{display:inline-block;width:13px;height:13px;margin:0 4px}p{margin:9px 0}b{color:#146957}</style>
<small>KIRI　/　屋久島　2020年2月・7月 各1〜7日 UTC</small>
<h1>風上の地形が違う62組で、上昇と凝結の条件を比較</h1>
<p>標高600〜800 mの南西斜面。7月の雲水輸送が風上の高い地形と重なる割合が大きい側をA、小さい側をBとしています。組番号は元の候補番号です。</p>
<p>5 km風上から起伏に沿って地上100 mを進むと仮定し、飽和に必要な上昇距離を比較。両地点で風速1 m/s以上、出発点の雲量5%未満かつ未飽和の時刻を集計しました。掲載値は観測された霧の確率や風の遮蔽効果を示しません。</p>
<p><i style="background:#087769"></i>対象地点までの標高差で足りる　<i style="background:#d2642b"></i>途中の高所だけで足りる　<i style="background:#a7bbc9"></i>上昇不足　<i style="background:#eef2f5"></i>比較対象外</p>
<p>各組を開くと毎時の判定が見られます。図は上段A、下段B。各日の左端が00時です。表の位置は画素中心で、調査適地や通行の可否は未確認です。</p>''']
    for i,pair in enumerate(data[7]['pair'][::2]):
        r=rows[pair,7]
        def pct(r,k):
            return f"{100*int(r[k])/int(r['both_clear']):.1f}%" if int(r['both_clear']) else '—'
        html.append(f'<details{" open" if i==0 else ""}><summary>組 {pair}　7月・対象までの標高差で足りる割合　A {pct(r,"A_net")}　B {pct(r,"B_net")}</summary>')
        html.append('<div><table><tr><th>側</th><th>北緯</th><th>東経</th><th>標高 m</th><th>傾斜 °</th><th>方位 °</th><th>7月の高仰角寄与</th></tr>')
        for side in 'AB':
            vals=[float(r[side+'_'+k]) for k in ['lat','lon','dsm','slope','aspect','exact_share_50']]
            html.append(f'<tr><th>{side}</th><td>{vals[0]:.5f}</td><td>{vals[1]:.5f}</td><td>{vals[2]:.1f}</td><td>{vals[3]:.1f}</td><td>{vals[4]:.1f}</td><td>{vals[5]:.1%}</td></tr>')
        html.append('</table></div>')
        for m in [2,7]:
            r=rows[pair,m]
            html.append(f'<p><b>{m}月　共通 {r["both_clear"]} / 168時点</b>　対象まで A {pct(r,"A_net")}・B {pct(r,"B_net")}　途中のみ A {pct(r,"A_ridge")}・B {pct(r,"B_ridge")}</p><div>'+timeline(data[m],i*2)+'</div>')
        html.append('</details>')
    Path('Kiri_Lift.html').write_text(''.join(html)+'</html>',encoding='utf8')
if __name__=='__main__':build()
