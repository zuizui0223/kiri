"""Package all 16 Kiri lee indicators and DSM in an offline Japanese map.

Run python -m scripts.lee_view with lee/layers and the static mountain
height COGs available. Values are rounded for display only, never truncated
to the legend maximum. Source COGs retain the original float values.
"""
import base64
import json
from pathlib import Path

import numpy as np
import rasterio


# Field name, label, unit, scale, colour ramp upper limit, displayed decimals,
# description and denominator field (empty for counts or heights).
FIELDS = [
    ("extra_m", "飽和高度を下回った後の雲水残存距離", "m", 1, 160, 1,
     "途中だけで飽和する経路で、最後に飽和高度を下回ってから液水が尽きるか終点に着くまでの平均水平距離です。終点より先は追跡していません。", "ridge"),
    ("after_m", "飽和高度を下回ってから終点までの距離", "m", 1, 4000, 1,
     "途中だけで飽和する経路で、最後に飽和高度を下回った場所から終点までの平均水平距離です。雲水が途中で尽きた後の区間も含みます。", "ridge"),
    ("after_s", "飽和高度を下回ってから終点までの時間", "秒", 1, 800, 1,
     "途中だけで飽和する経路で、最後に飽和高度を下回ってから終点までの時間を平均しました。各時点で終点の水平風速が一定と仮定します。", "ridge"),
    ("fraction_001", "途中だけで飽和した後の液水到達割合", "%", 100, 40, 1,
     "途中だけで平衡の飽和条件を満たす時点のうち、終点で液水が乾燥空気1 kgあたり0.01 g以上残った割合です。", "ridge"),
    ("reformed_share", "終点の雲水が再形成された割合", "%", 100, 40, 1,
     "終点で平衡の飽和条件を満たし、液水も0.01 g/kg以上ある時点に限り、途中で一度消えた後に再形成した割合を表示します。", "net_end001"),
    ("peak_gkg", "経路中の最大液水混合比の平均", "g/kg", 1, 0.7, 4,
     "途中だけで飽和する各経路に沿って、液水混合比の最大値を求めてから平均しました。単位は乾燥空気1 kgあたりの液水量です。", "ridge"),
    ("end_gkg", "終点の液水混合比の平均", "g/kg", 1, 0.015, 4,
     "途中だけで飽和する経路で、終点での液水混合比を平均しました。終点までに液水が尽きた時点もゼロとして含みます。", "ridge"),
    ("eligible", "判定できた時点数", "時点", 1, 168, 0,
     "週168時点のうち、風速1 m/s以上で5 km風上の地上100 mの空気が未飽和かつ雲量5%未満で、補間に必要なデータがそろう時点数です。", ""),
    ("ridge", "途中だけで飽和する時点数", "時点", 1, 70, 0,
     "風上5 kmからの経路で、途中の高所で飽和高度に達し、終点はその高度より低い時点数です。液水が残るかどうかは別に計算します。", ""),
    ("warm_ridge", "途中だけで飽和し全経路が0℃以上", "時点", 1, 70, 0,
     "途中だけで飽和した時点のうち、全経路で計算気温が0℃以上の時点数です。低温での氷相の影響を確認する目安です。", ""),
    ("arrive_001", "途中だけで飽和し終点に液水が到達", "時点", 1, 8, 0,
     "途中だけで飽和する経路で、終点に液水が0.01 g/kg以上残った時点数です。0.01 g/kgは試算用に選んだ基準です。", ""),
    ("arrive_any", "途中だけで飽和し終点の液水が正", "時点", 1, 12, 0,
     "途中だけで飽和する経路で、終点にわずかでも液水が残った時点数です。モデルのごく小さな残量も数えます。", ""),
    ("net", "終点で飽和条件を満たす時点数", "時点", 1, 150, 0,
     "終点までの正味標高差だけで平衡の飽和高度に達する時点数です。途中で一度飽和高度を下回る場合を含みます。", ""),
    ("net_repeat", "終点で飽和し途中で複数回上昇通過", "時点", 1, 60, 0,
     "終点で飽和条件を満たす時点のうち、飽和高度を下から上へ2回以上通過した時点数です。液水がその間に消えたかどうかは問いません。", ""),
    ("net_end001", "終点で飽和し液水も基準以上", "時点", 1, 150, 0,
     "終点で平衡の飽和条件を満たし、さらに計算した終点の液水混合比が0.01 g/kg以上だった時点数です。再形成割合の分母です。", ""),
    ("reformed", "消失後に雲水が再形成した時点数", "時点", 1, 40, 0,
     "終点で飽和し液水が基準以上の時点のうち、途中で液水が0.01 g/kg以上に達し、液水ゼロの区間が100 m以上続いてから再び基準以上になった時点数です。", ""),
    ("dsm_height_m", "地表の標高", "m", 1, 2000, 0,
     "Copernicus GLO-90の地表面モデルから、対象とした山岳画素を表示しました。樹冠などの高さを含む場合があります。", ""),
]


def build():
    payload = []
    for tile, place in [("N30E130", "屋久島"), ("N38E138", "佐渡北部")]:
        data = {}
        height = Path(f"layers/{tile}/static/{tile}_static_dsm_height_m.tif")
        with rasterio.open(height) as f:
            shape, tr, mask = f.shape, f.transform, f.read_masks(1) > 0
            meta = dict(name=place, w=f.width, h=f.height, west=f.bounds.left,
                        north=f.bounds.top, deg=tr.a)
            assert tr.a > 0 and tr.a == -tr.e
        for key, _, unit, scale, _, digits, _, den in FIELDS:
            parts = []
            paths = ([height] if key == "dsm_height_m" else
                     [Path(f"lee/layers/{tile}/{week}/{key}.tif")
                      for week in ("20200201-07", "20200701-07")])
            for path in paths:
                with rasterio.open(path) as src:
                    assert src.shape == shape and src.transform.almost_equals(tr)
                    assert src.crs.to_epsg() == 4326 and src.descriptions == (key,)
                    a = src.read(1, masked=True).astype(float) * scale
                assert a.min() >= 0 and np.isfinite(a.compressed()).all()
                assert not np.any((~np.ma.getmaskarray(a)) & ~mask)
                if den:
                    with rasterio.open(path.with_name(den + ".tif")) as src:
                        n = src.read(1, masked=True).filled(0)
                    assert np.array_equal(n == 0, np.ma.getmaskarray(a))
                    if scale == 100:
                        numerator = "arrive_001" if key == "fraction_001" else "reformed"
                        with rasterio.open(path.with_name(numerator + ".tif")) as src:
                            count = src.read(1, masked=True).filled(0)
                        np.testing.assert_allclose((a / scale * n).filled(0), count,
                                                   rtol=1e-6, atol=1e-5)
                code = np.rint(a * 10**digits)
                assert code.max() < 65535
                b = code.filled(65535).astype("<u2")
                assert np.array_equal(b == 65535, np.ma.getmaskarray(a))
                # Omit the empty margins outside the DSM. Counts fit in one
                # byte with a reserved 255 sentinel. The projection uses the
                # full-size arrays restored when a region is first displayed.
                if key != "dsm_height_m":
                    b = b[mask]
                if unit == "時点":
                    assert code.max() <= 168
                    b = np.where(b == 65535, 255, b).astype("u1")
                parts.append(base64.b64encode(b.tobytes()).decode())
            data[key] = parts
        payload.append(dict(meta, data=data))
    body = PAGE.replace("@@fields@@", json.dumps(FIELDS, ensure_ascii=False))
    body = body.replace("@@data@@", json.dumps(payload))
    Path("Kiri_Lee.html").write_text(body, encoding="utf-8")


PAGE = r'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kiri　尾根を越えた雲水の行方</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef3f3;color:#153943;font:15px/1.6 system-ui,sans-serif}main{max-width:1130px;margin:auto;padding:24px}
header{display:flex;align-items:end;justify-content:space-between;gap:12px;flex-wrap:wrap}small,label{font-size:12px;font-weight:650;color:#4c696f}
h1{letter-spacing:.035em;font-size:clamp(22px,3vw,30px);margin:0}header span{font-size:13px;color:#536c72}small{letter-spacing:.2em;color:#086860}
nav,.tool{display:flex;flex-wrap:wrap;gap:12px;align-items:end;margin:16px 0}select,button{border:1px solid #ccdadb;color:#173e48;background:white;border-radius:8px;padding:9px;font:600 15px system-ui}select{display:block;max-width:100%;margin-top:4px}button{cursor:pointer}button[aria-pressed=true]{color:white;background:#11645e;border-color:#11645e}label{max-width:100%}
article{border:1px solid #d8e5e5;background:#fff;border-radius:15px;overflow:hidden;display:grid;grid-template-columns:minmax(0,1fr) 324px}
.view{background:linear-gradient(#e5f0f3,#fafcfc);padding:14px;align-self:stretch;display:flex;flex-direction:column;justify-content:center}
canvas{width:100%;display:block;cursor:crosshair;touch-action:pan-y}aside{padding:22px;border-left:1px solid #e4eded}p{margin:.5em 0}h2{font-size:17px;margin:0}
#number{font-size:30px;color:#106359;font-weight:700;line-height:1.35}#coord{font-size:12px;color:#456971}#reason{font-size:13px;min-height:64px}
dl{display:grid;grid-template-columns:1fr auto;font-size:13px;gap:5px;margin:18px 0 0}dd{text-align:right;font-weight:650;margin:0}dt,dd{border-top:1px solid #e3eded;padding-top:6px}
#legend{display:flex;justify-content:center;gap:10px;align-items:center;font-size:12px;font-weight:600}#bar{height:10px;border-radius:5px;width:58%}
.tool{margin:0;justify-content:space-between;align-items:center}input{vertical-align:middle;width:92px;accent-color:#17655e}
footer{font-size:13px;color:#405e66;padding:10px 3px}.tip{font-size:12px;text-align:center;margin:9px 0 0;color:#557278}
@media(max-width:810px){article{grid-template-columns:1fr}main{padding:12px}.view{padding:9px}aside{border:0;padding:16px}nav{gap:6px}nav label:nth-child(3){width:100%}nav label:nth-child(3) select{width:100%}.tool{gap:8px}#reason{min-height:0}}
.scope{font-size:13px;color:#36565b;margin-top:14px}#den{font-size:13px;font-weight:700;color:#775124;margin-top:8px}.warn{background:#fff3d7;color:#62472a;padding:9px 12px;border-radius:8px}#cold:empty{display:none}
#bar{width:48%}#metric{max-width:100%;width:330px}#mid{font-size:11px;margin-top:3px;text-align:center}
@media(max-width:460px){#metric{font-size:14px}#number{font-size:26px}.tool input{width:70px}#angleVal,#scaleVal{font-size:11px}}
</style></head><body><main>
<header><div><small>KIRI　 /　山岳試作版　/　風下の雲水</small><h1>尾根を越えた雲水の行方</h1></div><span>2020年2月・7月の各1〜7日　｜　毎時・各168時点　UTC</span></header>
<p class="scope">5 km風上から見た地形で、飽和するのが途中だけの経路と、終点でも飽和する経路を分けて計算しました。</p>
<nav><label>山域<select id="site"><option>屋久島</option><option>佐渡北部</option></select></label>
<label>対象週<select id="week"><option>2月1〜7日</option><option selected>7月1〜7日</option></select></label>
<label>指標<select id="metric"></select></label><div><button id="flat" aria-pressed="false">平面</button> <button id="relief" aria-pressed="true">立体</button></div></nav>
<article><div class="view"><div class="tool"><label>回転 <input id="angle" type="range" min="-180" max="180" value="-25" step="5"> <span id="angleVal"></span></label>
<label>高さ <input id="scale" type="range" min="1" max="6" step="0.5" value="3"> <span id="scaleVal"></span></label>
<button id="reset">初期表示</button></div>
<canvas id="map" width="1080" height="704" aria-label="山域ごとの地形と雲の指標"></canvas>
<div id="legend">0 <div id="bar"></div><span id="max"></span></div>
<div id="mid"></div>
<div class="tip">タップで地点を選択。灰色は欠測または分母が5時点未満の平均・割合です。<br>色は凡例の上限で止まります。選択地点の数値には上限を設けていません。<br>立体表示には陰影が付きます。数値の比較には平面表示が便利です。</div></div>
<aside><small id="location"></small><h2 id="headline"></h2><div id="number"></div><div id="coord"></div><p id="den"></p><p id="reason"></p><dl id="all"></dl></aside></article>
<footer><p id="cold" class="warn"></p>
<p><strong>対象とした時刻</strong>　風速1 m/s以上で、5 km風上の出発点が未飽和かつ雲量5%未満の時刻に限りました。地上100 mの空気が起伏に沿って終点まで進むと仮定した試算です。雲や霧を直接観測した値ではありません。</p>
<p><strong>液水の基準</strong>　乾燥空気1 kgあたり0.01 g以上を基準としました。再形成は、一度この基準に達し、液水ゼロが100 m以上続いた後、再び終点で基準を満たす場合です。氷への変化、乱流による混合、降水による流出、植物への沈着は計算していません。</p>
<p><strong>地形と気象</strong>　地形は3秒角、気象はERA5の0.25度格子を補間しました。経路の地形は100 m刻みで、その間を直線で結びます。立体の高さは山の標高を示します。佐渡は北部タイルの範囲内です。数値は表示用に丸めています。</p>
<p>Derived terrain products produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA. All rights reserved.</p></footer>
<noscript>ブラウザでJavaScriptを有効にして開いてください。</noscript></main><script>
'use strict';
const fields=@@fields@@, regions=@@data@@;
const el=k=>document.getElementById(k), cv=el('map'),ctx=cv.getContext('2d'),W=cv.width,H=cv.height;
const heightKey=fields.length-1, q=65535;
const idx=Object.fromEntries(fields.map((f,i)=>[f[0],i]));
const denKeys=fields.map(f=>f[7]?idx[f[7]]:-1);
fields.forEach((f,j)=>el('metric').add(new Option(f[1],j)));
let oblique=true,region=null,ds,ix=0,pick=-1,bg,hit,xx,yy,buffer,cache={};
const val=(i,k)=>ds[i][k]/(10**fields[i][5]);
function unpack(key,n,byteCount=false){
 const bytes=Uint8Array.from(atob(region.data[key][n]),c=>c.charCodeAt(0));
 if(byteCount)return bytes;
 const words=new Uint16Array(bytes.length/2);
 for(let i=0;i<words.length;i++) words[i]=bytes[2*i]+256*bytes[2*i+1];
 return words;
}
function load(){
 const s=el('site').selectedIndex,t=el('week').selectedIndex;
 if(region!==regions[s])pick=-1;
 region=regions[s];ix=el('metric').selectedIndex;
 el('cold').textContent=t===0?'2月は経路の途中で0℃未満となる場合があります。特に佐渡北部では、液水だけを扱うモデルの解釈に注意が必要です。':'';

 if(!region.heights)region.heights=unpack('dsm_height_m',0);
 ds=fields.map(f=>{
   const k=f[0],key=[s,t,k].join('/');
   if(k==='dsm_height_m')return region.heights;
   if(!cache[key]){
     const byteCount=f[2]==='時点',src=unpack(k,t,byteCount);
     const out=new Uint16Array(region.heights.length).fill(q);
     let ptr=0;
     for(let j=0;j<out.length;j++)if(region.heights[j]!==q){
        const v=src[ptr++];out[j]=byteCount&&v===255?q:v;
     }
     if(ptr!==src.length)throw new Error('Unexpected layer dimensions');
     cache[key]=out;
   }
   return cache[key];
 });
 draw();
}
function missing(i,k){
 const d=denKeys[i];
 return ds[i][k]===q || (d>=0 && (ds[d][k]===q||ds[d][k]<5));
}
function rgba(x){return x.map(v=>'#'+v).join(',')}
function draw(){
 const {w,h,north,deg}=region,n=w*h,z=ds[heightKey],M=fields[ix];
 const rot=oblique?+el('angle').value*Math.PI/180:0,tilt=oblique?.88:0;
 const a=Math.cos(rot),b=Math.sin(rot),c=Math.cos(tilt),e=Math.sin(tilt),ex=oblique?+el('scale').value:1;
 el('angleVal').textContent=oblique?el('angle').value+'°':'0°';el('scaleVal').textContent=oblique?ex+'倍':'—';
 for(let id of ['angle','scale'])el(id).disabled=!oblique;
 el('relief').setAttribute('aria-pressed',oblique);el('flat').setAttribute('aria-pressed',!oblique);
 const pal=['net','net_repeat','net_end001','reformed','reformed_share'].includes(M[0])?['fff0cf','f5b76d','d0673e','913431','451938']:ix===heightKey?['e1ebdb','a6c397','638e7d','476578','383747']:['e2f1e9','83cdb8','239888','145570','17284d'];
 el('bar').style.background='linear-gradient(90deg,'+rgba(pal)+')';el('max').textContent=(['eligible','dsm_height_m'].includes(M[0])?'':'≥ ')+M[4]+' '+M[2];
 el('mid').textContent='中央色　'+(M[4]/2)+' '+M[2];
 const ramp=pal.map(s=>[0,2,4].map(i=>parseInt(s.slice(i,i+2),16)));
 xx=new Float32Array(n);yy=new Float32Array(n);let zz=new Float32Array(n),color=new Uint8ClampedArray(n*3);
 let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
 let dx=111320*deg*Math.cos((north-h*deg/2)*Math.PI/180),dy=111132*deg;
 for(let k=0;k<n;k++)if(z[k]!==q){
    let u=(k%w-w/2)*dx,v=(Math.floor(k/w)-h/2)*dy,x=a*u-b*v,y=b*u+a*v;
    xx[k]=x;yy[k]=y*c-z[k]*e*ex;zz[k]=y*e+z[k]*c*ex;
    x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,yy[k]);y1=Math.max(y1,yy[k]);
    let j=Math.min(4,4*val(ix,k)/M[4]),t=Math.min(3,Math.floor(j)),r=j-t;
    const slope=(p)=>p>=0&&p<n&&z[p]!==q?z[p]-z[k]:0;
    let shade=oblique?Math.min(1.15,Math.max(.6,.93+.23*((slope(w+k)-slope(k-w))/dy+(slope(k+1)-slope(k-1))/dx))):1;
    for(let m=0;m<3;m++)color[3*k+m]=(missing(ix,k)?182:((1-r)*ramp[t][m]+r*ramp[t+1][m]))*shade;
 }
 let scale=Math.min((W-100)/(x1-x0),(H-82)/(y1-y0));
 for(let k=0;k<n;k++){xx[k]=(xx[k]-(x0+x1)/2)*scale+W/2;yy[k]=(yy[k]-(y0+y1)/2)*scale+H/2}
 hit=new Int32Array(W*H).fill(-1);
 const depth=new Float32Array(W*H).fill(-Infinity);
 const frame=ctx.createImageData(W,H),pix=frame.data;
 function triangle(i,j,k){
    if(z[i]===q||z[j]===q||z[k]===q)return;
    let x=xx[i],y=yy[i],u=xx[j]-x,v=yy[j]-y,r=xx[k]-x,s=yy[k]-y,det=u*s-v*r;
    if(Math.abs(det)<.0001)return;
    let left=Math.floor(Math.min(x,x+u,x+r)),right=Math.ceil(Math.max(x,x+u,x+r)),
        top=Math.floor(Math.min(y,y+v,y+s)),bottom=Math.ceil(Math.max(y,y+v,y+s));
    for(let Y=top;Y<=bottom;Y++)for(let X=left;X<=right;X++){
       let l=((X-x)*s-(Y-y)*r)/det,m=((Y-y)*u-(X-x)*v)/det,o=1-l-m;
       if(l<-.0001||m<-.0001||o<-.0001)continue;
       let p=Y*W+X,d=o*zz[i]+l*zz[j]+m*zz[k];if(d<=depth[p])continue;
       let f=o>l?(o>m?i:k):(l>m?j:k);
       hit[p]=f;depth[p]=d;
       for(let h=0;h<3;h++)pix[4*p+h]=color[f*3+h];
       pix[p*4+3]=255;
    }
 }
 for(let r=0;r<h-1;r++)for(let j=0;j<w-1;j++){
   let k=r*w+j;triangle(k,k+1,k+w);triangle(k+1,k+w+1,k+w);
 }
 ctx.putImageData(frame,0,0);
 ctx.save();ctx.translate(62,74);ctx.rotate(Math.atan2(b,a*c));
 ctx.fillStyle='#184755';ctx.beginPath();ctx.moveTo(0,-27);ctx.lineTo(-9,15);ctx.lineTo(0,9);ctx.lineTo(9,15);ctx.fill();ctx.restore();
 ctx.font='bold 20px sans-serif';ctx.textAlign='center';ctx.fillStyle='#184755';
 let nr=Math.atan2(b,a*c);ctx.fillText('N',62+42*Math.sin(nr),80-42*Math.cos(nr));
 bg=ctx.getImageData(0,0,W,H);
 if(pick<0||hit.indexOf(pick)<0){
    let nearest=Infinity;
    for(let j=0;j<hit.length;j++)if(hit[j]>=0&&!missing(ix,hit[j])){
        let r=(j%W-W/2)**2+(Math.floor(j/W)-H/2)**2;
        if(r<nearest){nearest=r;pick=hit[j]}
    }
 }
 focusPoint(pick)
}
function focusPoint(k){
 if(!Number.isInteger(k)||k<0||k>=region.w*region.h)return;
 pick=k;ctx.putImageData(bg,0,0);ctx.beginPath();ctx.arc(xx[k],yy[k],9,0,Math.PI*2);
 ctx.lineWidth=6;ctx.strokeStyle='white';ctx.stroke();ctx.lineWidth=3;ctx.strokeStyle='#172842';ctx.stroke();ctx.fillStyle='#ffbe46';ctx.fill();
 let {w,north,west,deg,name}=region;
 const read=i=>missing(i,k)?'—':val(i,k).toFixed(fields[i][5])+' '+fields[i][2];
 el('location').textContent=name+'　/　'+el('week').selectedOptions[0].text;
 el('coord').textContent='北緯 '+(north-(Math.floor(k/w)+.5)*deg).toFixed(5)+'°　東経 '+(west+(k%w+.5)*deg).toFixed(5)+'°';
 el('headline').textContent=fields[ix][1];el('number').textContent=read(ix);
 el('reason').textContent=fields[ix][6];
 const den=denKeys[ix];
 const group=den===idx.ridge?'途中だけで飽和':'終点で飽和し液水も基準以上';
 el('den').textContent=den<0?'':(ds[den][k]===q?'分母のデータなし':'分母　'+group+' '+read(den)+(ds[den][k]<5?'（5時点未満）':''));
 const labels=[['標高','dsm_height_m'],['判定対象','eligible'],['途中だけで飽和','ridge'],['うち全経路が0℃以上','warm_ridge'],['うち終点の液水が基準以上','arrive_001'],['液水到達割合','fraction_001'],['終点までの距離','after_m'],['雲水残存距離','extra_m'],['終点で飽和','net'],['うち液水も基準以上','net_end001'],['そのうち再形成','reformed'],['再形成割合','reformed_share']];
 el('all').innerHTML=labels.map(([t,f])=>'<dt>'+t+'</dt><dd>'+read(idx[f])+'</dd>').join('');
}
cv.addEventListener('click',ev=>{let r=cv.getBoundingClientRect();focusPoint(hit[Math.floor((ev.clientY-r.top)*H/r.height)*W+Math.floor((ev.clientX-r.left)*W/r.width)])});
for(let id of ['site','week','metric'])el(id).onchange=load;
let tick=0;for(let id of ['angle','scale'])el(id).oninput=()=>{cancelAnimationFrame(tick);tick=requestAnimationFrame(draw)};
el('flat').onclick=()=>{oblique=false;draw()};el('relief').onclick=()=>{oblique=true;draw()};
el('reset').onclick=()=>{el('scale').value=3;el('angle').value=-25;pick=-1;oblique=true;draw()};
load();
</script></body></html>'''

if __name__ == '__main__':
    build()
