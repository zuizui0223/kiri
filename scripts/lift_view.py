"""Assemble a local terrain viewer from the stand-alone layer release."""
import base64
import json
from pathlib import Path
import numpy as np
import rasterio
# key, Japanese label, unit, scale, chosen display ceiling, precision, description
FIELDS=[
('net_share','対象までの標高差で足りる割合','%',100,100,1,'5 km風上から対象地点までの正味標高差が、飽和に必要な上昇距離以上となる割合。途中で先に届く場合も含みます。'),
('ridge_share','途中の高所だけで足りる割合','%',100,100,1,'出発点から途中の最高点までなら飽和に届き、対象地点までの正味標高差では届かない割合。雲がその後も残るかは不明です。'),
('clear','上昇を判定できた時点数','時点',1,168,0,'風速1 m/s以上で、5 km風上の地上100 mの空気が雲量5%未満かつ未飽和である毎時の標本数。'),
('cf50_frequency','雲量50%以上の頻度','%',100,32,1,'地表高度のモデル雲量が50%以上となった毎時標本数を、週の168時点で割った値です。'),
('cf50_starts','雲量50%以上への移行','回',1,12,0,'前の時刻の雲量が50%未満で、次の時刻に50%以上になった回数。週の最初の標本は開始に数えません。'),
('cf50_longest_samples','雲量50%以上の最長連続','標本',1,20,0,'連続した毎時標本の最大数。例えば6標本の両端は5時間差です。週をまたぐ継続時間はわかりません。'),
('mean_cf','平均雲量','%',100,35,1,'モデルの雲量を地表の標高に補間し、全168時点で平均しました。観測された霧の発生確率は未推定です。'),
('mean_g_m3','平均雲液水濃度','mg/m³',1000,55,2,'地表高度の格子平均雲液水濃度を全168時点で平均。雲の中だけの濃度や視程は未推定です。'),
('horizontal','水平雲水輸送','mg/m²/s',1000,460,1,'各時刻の雲液水濃度と水平風速の積を平均した潜在輸送量です。'),
('slope_flux_1','斜面に向かう雲水輸送','mg/m²/s',1000,210,1,'水平輸送のうち斜面に向かう成分です。森林が捕捉する水量や降水量への換算はできません。'),
('share_5km','高い風上地形がある時の輸送割合','%',100,100,1,'斜面に向かう輸送のうち、風上300 m〜5 kmに仰角10°以上の地形がある時の寄与率です。輸送ゼロは欠測です。'),
('dsm_height_m','地表の標高','m',1,2000,0,'地形はCopernicus GLO-90の地表面モデル。樹冠などを含みます。山岳の対象画素だけを表示しています。')]
def build():
    payload=[]
    for tile,place in [('N30E130','屋久島'),('N38E138','佐渡北部')]:
        data={}
        for key,title,unit,scale,cap,digits,info in FIELDS:
            parts=[]
            for period in (['static'] if key=='dsm_height_m' else ['20200201-07','20200701-07']):
                with rasterio.open(f'layers/{tile}/{period}/{tile}_{period}_{key}.tif') as f:
                    a=f.read(1,masked=True).astype(float)*scale
                    assert a.max()<=cap and a.min()>=0
                    b=np.rint(a*10**digits).filled(65535).astype('<u2')
                    assert np.all((b==65535)==np.ma.getmaskarray(a))
                    parts.append(base64.b64encode(b.tobytes()).decode())
                    meta=dict(name=place,w=f.width,h=f.height,west=f.bounds.left,north=f.bounds.top,deg=f.transform.a)
            data[key]=parts
        payload.append(dict(meta,data=data))
    body=PAGE.replace('@@fields@@',json.dumps(FIELDS,ensure_ascii=False)).replace('@@data@@',json.dumps(payload))
    Path('Kiri_Mountains.html').write_text(body,encoding='utf-8')

PAGE=r'''<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kiri　山の雲と地形</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef3f3;color:#153943;font:15px/1.6 system-ui,sans-serif}main{max-width:1130px;margin:auto;padding:24px}
header{display:flex;align-items:end;justify-content:space-between;gap:12px;flex-wrap:wrap}small,label{font-size:12px;font-weight:650;color:#4c696f}
h1{letter-spacing:.035em;font-size:clamp(22px,3vw,30px);margin:0}header span{font-size:13px;color:#536c72}small{letter-spacing:.2em;color:#086860}
nav,.tool{display:flex;flex-wrap:wrap;gap:12px;align-items:end;margin:16px 0}select,button{border:1px solid #ccdadb;color:#173e48;background:white;border-radius:8px;padding:9px;font:600 15px system-ui}select{display:block;max-width:100%;margin-top:4px}button{cursor:pointer}button[aria-pressed=true]{color:white;background:#11645e;border-color:#11645e}label{max-width:100%}
article{border:1px solid #d8e5e5;background:#fff;border-radius:15px;overflow:hidden;display:grid;grid-template-columns:minmax(0,1fr) 324px}
.view{background:linear-gradient(#e5f0f3,#fafcfc);padding:14px;align-self:stretch;display:flex;flex-direction:column;justify-content:center}
canvas{width:100%;display:block;cursor:crosshair;touch-action:pan-y}aside{padding:22px;border-left:1px solid #e4eded}p{margin:.5em 0}h2{font-size:17px;margin:0}
#number{font-size:34px;color:#106359;font-weight:700;line-height:1.35}#coord{font-size:12px;color:#456971}#reason{font-size:13px;min-height:64px}
dl{display:grid;grid-template-columns:1fr auto;font-size:13px;gap:7px;margin:18px 0 0}dd{text-align:right;font-weight:650;margin:0}dt,dd{border-top:1px solid #e3eded;padding-top:6px}
#legend{display:flex;justify-content:center;gap:10px;align-items:center;font-size:12px;font-weight:600}#bar{height:10px;border-radius:5px;width:58%}
.tool{margin:0;justify-content:space-between;align-items:center}input{vertical-align:middle;width:92px;accent-color:#17655e}
footer{font-size:12px;color:#536a71;padding:10px 3px}.tip{font-size:12px;text-align:center;margin:9px 0 0;color:#557278}
@media(max-width:810px){article{grid-template-columns:1fr}main{padding:12px}.view{padding:9px}aside{border:0;padding:16px}nav{gap:6px}nav label:nth-child(3){width:100%}nav label:nth-child(3) select{width:100%}.tool{gap:8px}#reason{min-height:0}}
</style></head><body><main>
<header><div><small>KIRI　 /　山岳試作版</small><h1>山の雲と地形</h1></div><span>2020年の2週間　｜　毎時・各168時点　UTC</span></header>
<nav><label>山域<select id="site"><option>屋久島</option><option>佐渡北部</option></select></label>
<label>対象週<select id="week"><option>2月1〜7日</option><option selected>7月1〜7日</option></select></label>
<label>指標<select id="metric"></select></label><div><button id="flat" aria-pressed="false">平面</button> <button id="relief" aria-pressed="true">立体</button></div></nav>
<article><div class="view"><div class="tool"><label>回転 <input id="angle" type="range" min="-180" max="180" value="-25" step="5"> <span id="angleVal"></span></label>
<label>高さ <input id="scale" type="range" min="1" max="6" step="0.5" value="3"> <span id="scaleVal"></span></label>
<button id="reset">初期表示</button></div>
<canvas id="map" width="1080" height="704" aria-label="山域ごとの地形と雲の指標"></canvas>
<div id="legend">0 <div id="bar"></div><span id="max"></span></div>
<div class="tip">山の上をタップして地点を選択。立体の色には陰影が付いています。</div></div>
<aside><small id="location"></small><h2 id="headline"></h2><div id="number"></div><div id="coord"></div><p id="reason"></p><dl id="all"></dl></aside></article>
<footer><p>上昇の2指標は、風速1 m/s以上で5 km風上の雲量が5%未満かつ未飽和の時刻に限ります。空気が地上100 mを地形に沿って進むと仮定し、該当12時点未満は灰色で表示します。灰色には欠測も含みます。</p>
<p>地形に合わせた表示間隔は3秒角です。大気はERA5の0.25度格子を補間しました。立体表示の高さは地表の標高です。雲の厚さや霧の実測値を表すものではありません。佐渡は北部タイルの範囲内です。数値は表示用に丸めています。</p>
<p>Derived terrain products produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA. All rights reserved.</p></footer>
<noscript>ブラウザでJavaScriptを有効にして開いてください。</noscript></main><script>
'use strict';
const fields=@@fields@@, regions=@@data@@;
const el=k=>document.getElementById(k), cv=el('map'),ctx=cv.getContext('2d'),W=cv.width,H=cv.height;
const heightKey=fields.length-1, q=65535;
fields.forEach((f,j)=>el('metric').add(new Option(f[1],j)));
let oblique=true,region=null,ds,ix=0,pick=-1,bg,hit,xx,yy,buffer,cache={};
const val=(i,k)=>ds[i][k]/(10**fields[i][5]);
function load(){
 const s=el('site').selectedIndex,t=el('week').selectedIndex;
 if(region!==regions[s])pick=-1;
 region=regions[s];ix=el('metric').selectedIndex;
 ds=fields.map(f=>{let k=f[0],n=k==='dsm_height_m'?0:t,key=[s,n,k].join('/');
 if(!cache[key])cache[key]=new Uint16Array(Uint8Array.from(atob(region.data[k][n]),c=>c.charCodeAt(0)).buffer);
 return cache[key]});
 draw();
}
function missing(i,k){return ds[i][k]===q||(i<2&&ds[2][k]<12)}
function rgba(x){return x.map(v=>'#'+v).join(',')}
function draw(){
 const {w,h,north,deg}=region,n=w*h,z=ds[heightKey],M=fields[ix];
 const rot=oblique?+el('angle').value*Math.PI/180:0,tilt=oblique?.88:0;
 const a=Math.cos(rot),b=Math.sin(rot),c=Math.cos(tilt),e=Math.sin(tilt),ex=oblique?+el('scale').value:1;
 el('angleVal').textContent=oblique?el('angle').value+'°':'0°';el('scaleVal').textContent=oblique?ex+'倍':'—';
 for(let id of ['angle','scale'])el(id).disabled=!oblique;
 el('relief').setAttribute('aria-pressed',oblique);el('flat').setAttribute('aria-pressed',!oblique);
 const pal=(ix===1||ix===9)?['fff0cf','f5b76d','d0673e','913431','451938']:ix===heightKey?['e1ebdb','a6c397','638e7d','476578','383747']:['e2f1e9','83cdb8','239888','145570','17284d'];
 el('bar').style.background='linear-gradient(90deg,'+rgba(pal)+')';el('max').textContent=M[4]+' '+M[2];
 const ramp=pal.map(s=>[0,2,4].map(i=>parseInt(s.slice(i,i+2),16)));
 xx=new Float32Array(n);yy=new Float32Array(n);let zz=new Float32Array(n),color=new Uint8ClampedArray(n*3);
 let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
 let dx=111320*deg*Math.cos((north-h*deg/2)*Math.PI/180),dy=111132*deg;
 for(let k=0;k<n;k++)if(z[k]!==q){
    let u=(k%w-w/2)*dx,v=(Math.floor(k/w)-h/2)*dy,x=a*u-b*v,y=b*u+a*v;
    xx[k]=x;yy[k]=y*c-z[k]*e*ex;zz[k]=y*e+z[k]*c*ex;
    x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,yy[k]);y1=Math.max(y1,yy[k]);
    let j=4*val(ix,k)/M[4],t=Math.min(3,Math.floor(j)),r=j-t;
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
 if(k<0)return;
 pick=k;ctx.putImageData(bg,0,0);ctx.beginPath();ctx.arc(xx[k],yy[k],9,0,Math.PI*2);
 ctx.lineWidth=6;ctx.strokeStyle='white';ctx.stroke();ctx.lineWidth=3;ctx.strokeStyle='#172842';ctx.stroke();ctx.fillStyle='#ffbe46';ctx.fill();
 let {w,north,west,deg,name}=region;
 const read=i=>missing(i,k)?'—':val(i,k).toFixed(fields[i][5])+' '+fields[i][2];
 el('location').textContent=name+'　/　'+el('week').selectedOptions[0].text;
 el('coord').textContent='北緯 '+(north-(Math.floor(k/w)+.5)*deg).toFixed(5)+'°　東経 '+(west+(k%w+.5)*deg).toFixed(5)+'°';
 el('headline').textContent=fields[ix][1];el('number').textContent=read(ix);
 el('reason').textContent=fields[ix][6];
 el('all').innerHTML=['標高','上昇判定の分母','対象までで足りる','途中だけで足りる','雲量50%以上','移行回数','最長連続','平均雲液水濃度','斜面への輸送'].map((t,j)=>'<dt>'+t+'</dt><dd>'+read([11,2,0,1,3,4,5,7,9][j])+'</dd>').join('');
}
cv.addEventListener('click',ev=>{let r=cv.getBoundingClientRect();focusPoint(hit[Math.floor((ev.clientY-r.top)*H/r.height)*W+Math.floor((ev.clientX-r.left)*W/r.width)])});
for(let id of ['site','week','metric'])el(id).onchange=load;
let tick=0;for(let id of ['angle','scale'])el(id).oninput=()=>{cancelAnimationFrame(tick);tick=requestAnimationFrame(draw)};
el('flat').onclick=()=>{oblique=false;draw()};el('relief').onclick=()=>{oblique=true;draw()};
el('reset').onclick=()=>{el('scale').value=3;el('angle').value=-25;pick=-1;oblique=true;draw()};
load();
</script></body></html>'''
if __name__=='__main__':build()
