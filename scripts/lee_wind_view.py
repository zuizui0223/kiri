"""Offline viewer of Kiri's 16 wind directions × 3 humidity conditions."""
import base64
import json
from pathlib import Path

import numpy as np

from scripts.lee_terrain import TILES, targets


def b64(values):
    return base64.b64encode(values.tobytes(order='C')).decode('ascii')


def package(tile, source):
    s = targets(tile)
    with np.load(source / f'{tile}.npz', allow_pickle=False) as f:
        a = f['state']
    n = len(s['r'])
    if a.shape != (16, 3, n) or a.dtype != np.uint8 or a.max() > 2:
        raise ValueError(f'{tile}: expected 16 x 3 x {n}, states 0,1,2')
    # Four codes per byte in little-endian bit order. Keep the model's
    # original pixel indexing even if the target list isn't sorted.
    packed = (a.reshape(-1, 4) << np.arange(0, 8, 2, dtype=np.uint8)).sum(1, dtype=np.uint8)
    np.testing.assert_array_equal((packed[:, None] >> np.arange(0, 8, 2) & 3).reshape(a.shape), a)
    grid = s['grid']
    ix = np.ravel_multi_index((s['r'], s['c']), grid.shape)
    assert np.isfinite(grid).all() and len(np.unique(ix)) == n
    np.testing.assert_allclose(grid.ravel()[ix], s['h'], rtol=0, atol=.0001)
    ox, sx, _, oy, _, sy = s['tr']
    return dict(tile=tile, cols=grid.shape[1], rows=grid.shape[0],
                lon=ox + sx*(int(s['x0'])+.5), lat=oy + sy*(int(s['y0'])+.5),
                sx=sx, sy=sy, z=b64(grid.astype('<f8')),
                index=b64(ix.astype('<u4')), height=b64(s['h'].astype('<f8')), codes=b64(packed))


def build(source=Path('lee_cross/wind'), out=Path('dist/Kiri_Wind.html')):
    data = [package(tile, source) for tile in TILES]
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(PAGE.replace('__PAYLOAD__', json.dumps(data, separators=(',', ':'))), encoding='utf-8')
    print(out, out.stat().st_size)


PAGE = r'''<!doctype html>
<html lang="ja">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Kiri 風上の地形と雲水の再形成</title>
<style>
*{box-sizing:border-box}body{margin:0;font:14px/1.6 system-ui,"Hiragino Sans","Yu Gothic",sans-serif;color:#193b42;background:#f2f6f4;font-variant-numeric:tabular-nums}
main{max-width:1320px;padding:20px 3%;margin:auto}
header{display:flex;align-items:center;gap:20px;margin-bottom:15px}
.brand{font-weight:900;letter-spacing:.22em;font-size:22px;color:#007064;border-right:1px solid #becdc9;padding-right:18px}
h1,h2,p{margin:0}h1{font-size:clamp(17px,2vw,24px);letter-spacing:.03em}h2{font-size:16px}
small,.muted,footer,details{font-size:12px;color:#496568}.muted{line-height:1.7}
section,.bar,details{min-width:0;background:#fff;border:1px solid #dae4df;border-radius:14px;padding:18px}
.bar,.line,.row,.seg,.legend{display:flex;align-items:center}.bar,.line{justify-content:space-between;gap:10px;flex-wrap:wrap}
.row{gap:8px;flex-wrap:wrap}.bar{margin-bottom:15px;padding:13px 18px}
.seg{background:#eef3f0;border-radius:9px;padding:3px}
button,select{border:none;font:inherit;font-weight:600;font-size:13px;cursor:pointer;color:#204646;background:transparent;padding:8px 13px;border-radius:7px}
button:hover,select:hover{background:#dbe7e2}
button[aria-pressed=true]{background:#13594f;color:white}
button:focus-visible,select:focus-visible,canvas:focus-visible{outline:3px solid #c77c10;outline-offset:2px}
#wind{background:#fff;min-width:125px} .step{padding:8px 12px;font-weight:800}
label,.key{color:#506967;font-size:13px;font-weight:600}
.grid{display:grid;grid-template-columns:1.05fr 1fr;gap:15px}
.line{margin-bottom:10px}.legend{font-size:12px;flex-wrap:wrap;gap:4px 14px;margin:9px 0}
.legend span{display:flex;align-items:center;gap:5px}
i{display:inline-block;width:12px;height:12px;border-radius:3px}
#map{cursor:crosshair;display:block;width:100%;border-radius:10px;touch-action:manipulation}
#chart{display:block;width:100%;height:214px}
#example{font-size:12px;background:#ebe6f7;color:#503575;padding:6px 10px}
#example:disabled{opacity:.45;cursor:default}
.compare{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:4px;margin-top:14px;background:#f1f5f3;padding:9px;border-radius:9px}
.compare button{font-size:12px;padding:6px 8px}
#comparePoint{border:1px solid #b6cdc3}
#status{color:white;display:inline-block;border-radius:6px;padding:4px 10px;font-weight:bold;font-size:13px}
#coords{font-size:13px;color:#425e64}
#readouts{display:grid;grid-template-columns:repeat(3,1fr);padding:10px 0;margin:10px 0;background:#f2f6f4;border-radius:8px}
#readouts div{padding-left:12px;border-left:1px solid #d2ded9}
#readouts div:first-child{border:0}strong{display:block;font-size:20px;line-height:1.2}
#matrix{display:grid;grid-template-columns:36px repeat(16,minmax(0,1fr));gap:3px;font-size:10px;margin:8px 0;align-items:center;text-align:center}
#matrix span:nth-child(-n+17):not(:first-child){writing-mode:vertical-rl;justify-self:center;align-self:end;letter-spacing:.06em}
#matrix button{position:relative;height:29px;padding:0;border-radius:3px;font-size:14px;color:white}
#matrix button:hover{opacity:.78}#matrix button[aria-pressed=true]{outline:2px solid #152a31;outline-offset:1px;z-index:1}
#matrix span{font-size:11px;line-height:1.1}
.rule{margin:10px 0 11px;border-top:1px solid #e0e9e5}
details{margin-top:14px}summary{cursor:pointer;font-size:14px;font-weight:bold;color:#284b4d}
details p{margin-top:10px}footer{margin:12px 0;overflow-wrap:anywhere}
@media(max-width:1020px){.bar{gap:7px;padding:12px}.bar button{padding:8px}.grid{gap:10px}section{padding:12px}}
@media(max-width:850px){.grid{grid-template-columns:1fr}main{max-width:660px}#map{max-height:none}.bar{display:grid}.row{justify-content:space-between}header{gap:12px}.brand{font-size:18px;padding-right:10px}}
@media(max-width:440px){main{padding:12px 9px}.line{gap:5px}.bar{padding:9px 10px}.bar button{padding:7px}.legend{gap:4px 10px}h2{font-size:15px}#matrix{gap:2px;grid-template-columns:30px repeat(16,minmax(0,1fr))}#matrix button{font-size:12px}#matrix span{font-size:10px}#coords{font-size:12px}strong{font-size:17px}#readouts div{padding-left:7px}.key{font-size:12px}#readouts small{font-size:11px}}
</style>
<main>
<header><div class="brand">KIRI</div><div><h1>風上の地形と雲水の再形成</h1><p class="muted">風上 5 km の地形をたどるモデル試験　｜　地上 100 m・風速 10 m/s</p></div></header>
<div class="bar">
<div class="row"><span class="key">山域</span><div class="seg" id="sites"><button>屋久島</button><button>佐渡北部</button></div></div>
<div class="row"><label for="wind">風の吹いてくる方角</label><div class="seg"><button class="step" id="prev" aria-label="風向を反時計回りに変える">‹</button><select id="wind"></select><button id="next" class="step" aria-label="風向を時計回りに変える">›</button></div></div>
<div class="row"><span class="key">飽和までの上昇量</span><div class="seg" id="levels"><button>100 m</button><button>300 m</button><button>500 m</button></div></div>
</div>
<div class="grid">
<section>
<div class="line"><h2 id="area"></h2><button id="example">次の再形成地点</button></div>
<canvas id="map" tabindex="0" aria-label="色の付いた地点を選択。矢印キーでも移動できます"></canvas>
<div class="legend"><span><i style="background:#623fa2"></i>再形成あり</span><span><i style="background:#008577"></i>再形成なし</span><span><i style="background:#9aabbb"></i>終点条件を満たさず</span></div>
<p class="muted" id="count"></p>
<p class="muted">標高 300 m 以上 1,000 m 未満の色付きの地点を選ぶと、風上からの断面が切り替わります。灰色の陰影と海は対象外です。</p>
</section>
<section>
<div class="line"><h2>選んだ地点の風上断面</h2><span id="status" aria-live="polite"></span></div>
<p id="coords"></p>
<div id="readouts"><div><small>風上の標高</small><strong id="source"></strong></div><div><small>終点の標高</small><strong id="target"></strong></div><div><small>標高差</small><strong id="rise"></strong></div></div>
<canvas id="chart" aria-label="風上から終点までの標高と地上100 mを通る空気の高度、飽和高度"></canvas>
<p class="muted" id="explain"></p>
<div class="rule"></div>
<h2>この地点の全 48 条件</h2>
<div id="matrix"></div>
<p class="muted">列は風向、行は飽和までの上昇量（m）。マスを選ぶと地図と断面が切り替わります。● は再形成あり、色は地図と共通です。</p>
<div class="compare"><button id="comparePoint">比較地点へ移動</button><div id="pair" class="seg"><button>南西風</button><button>北西風</button></div></div>
<p id="pairText" class="muted" aria-live="polite"></p>
</section>
</div>
<details><summary>判定方法・データと解釈の範囲</summary>
<p>出発点の気温 21 ℃、気圧 950 hPa、液水ゼロ。指定した上昇量で飽和するよう比湿を設定しました。上昇量が小さいほど湿った空気です。地表面に沿って地上 100 m を進むと仮定し、5 km の断面を水平 100 m 刻みで補間しています。線の交差だけで実際の液水の消失や再形成は判定できません。</p>
<p>終点条件は終点で空気の高度が飽和高度以上で、乾燥空気 1 kg 当たり液水 0.01 g 以上となることです。途中でこの量に達した液水が完全に消えた区間が 100 m 以上続き、その後再び形成されて終点条件も満たす場合を「再形成あり」とします。「再形成なし」は終点条件を満たし、この再形成基準には該当しない場合です。</p>
<p>地図の件数は全対象画素の単純集計です。地形区分の構成をそろえた比較表とは集計方法が異なります。風向と湿度の組み合わせに頻度の重みはありません。実測の霧、年間の発生確率、地表への水分供給量は推定していません。地図は北を上にした近似表示で、縮尺は中央緯度で換算しています。</p>
</details>
<footer>地形データ　Copernicus GLO-90　·　Derived terrain products produced using Copernicus WorldDEM-90 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA. All rights reserved.</footer>
</main>
<script>
'use strict';
const data=__PAYLOAD__;
const $=id=>document.getElementById(id), dirs='北 北北東 北東 東北東 東 東南東 南東 南南東 南 南南西 南西 西南西 西 西北西 北西 北北西'.split(' '),
      levels=[100,300,500], names=['屋久島','佐渡北部'], states=['終点条件を満たさず','再形成なし','再形成あり'],
      colors=['#9aabbb','#008577','#623fa2'], rgb=[[154,171,187],[0,133,119],[98,63,162]], pi=Math.PI/180;
function unpack(b64,Type){
  const bytes=Uint8Array.from(atob(b64),x=>x.charCodeAt(0));
  if(new Uint16Array(new Uint8Array([1,0]).buffer)[0]!==1 && Type.BYTES_PER_ELEMENT>1)
    for(let i=0;i<bytes.length;i+=Type.BYTES_PER_ELEMENT)bytes.subarray(i,i+Type.BYTES_PER_ELEMENT).reverse();
  return new Type(bytes.buffer);
}
for(const t of data){
  t.z=unpack(t.z,Float64Array);t.index=unpack(t.index,Uint32Array);t.codes=unpack(t.codes,Uint8Array);
  t.height=unpack(t.height,Float64Array);t.n=t.index.length;t.dx=111320*t.sx*Math.cos(pi*(t.lat+t.rows*t.sy/2));t.dy=-111132*t.sy;
  t.ratio=t.cols*t.dx/(t.rows*t.dy);
  t.back=new ImageData(t.cols,t.rows);
  t.z.forEach((z,k)=>{
    const slope=(t.z[k-1]-t.z[k+1])/(2*t.dx)+(t.z[k-t.cols]-t.z[k+t.cols])/(2*t.dy);
    const level=Math.max(112,Math.min(244,216+65*(slope||0)-z*.016));
    t.back.data.set(z>0?[level+3,level+3,level,255]:[223,237,240,255],4*k);
  });
}
let region=1,wind=10,level=1,point=0,profile;
const map=$('map'),chart=$('chart'),tmp=document.createElement('canvas');
function code(t,i,b=wind,l=level){const k=(3*b+l)*t.n+i;return t.codes[k>>2]>>((k%4)*2)&3}
function sample(t,x,y){
  const i=Math.floor(x),j=Math.floor(y),k=i+j*t.cols,z=t.z,c=t.cols,u=x-i,v=y-j;
  return (1-v)*((1-u)*z[k]+u*z[k+1])+v*((1-u)*z[k+c]+u*z[k+c+1]);
}
function path(t,i,b){
  const k=t.index[i],x=k%t.cols,y=Math.floor(k/t.cols),lat=t.lat+y*t.sy,lon=t.lon+x*t.sx;
  const dx=5000*Math.sin(22.5*b*pi)/(111320*t.sx*Math.cos(lat*pi)),dy=-5000*Math.cos(22.5*b*pi)/t.dy;
  const z=Array.from({length:51},(_,j)=>sample(t,x+dx*(50-j)/50,y+dy*(50-j)/50));
  z[50]=t.height[i];return {x,y,lat,lon,dx,dy,z};
}
function canvas(el){
  const w=el.clientWidth,h=el.clientHeight,s=Math.max(2,devicePixelRatio);
  el.width=Math.round(w*s);el.height=Math.round(h*s);
  const c=el.getContext('2d');c.scale(s,s);c.font='12px system-ui, sans-serif';return [c,w,h];
}
function line(c,pts,col,lw,dash=[]){
  c.beginPath();pts.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));
  c.strokeStyle=col;c.lineWidth=lw;c.setLineDash(dash);c.stroke();c.setLineDash([]);
}
function diagram(){
  const t=data[region],p=profile;
  map.style.height=Math.round(map.clientWidth/t.ratio)+'px';
  const [c,w,h]=canvas(map),a=w/t.cols,b=h/t.rows;
  const im=new ImageData(t.back.data.slice(),t.cols,t.rows);
  t.index.forEach((k,i)=>im.data.set(rgb[code(t,i)],4*k));
  tmp.width=t.cols;tmp.height=t.rows;tmp.getContext('2d').putImageData(im,0,0);
  c.imageSmoothingEnabled=false;c.drawImage(tmp,0,0,w,h);
  c.fillStyle='#ffffffee';c.fillRect(10,10,28,46);c.fillStyle='#153b43';c.textAlign='center';c.fillText('N',24,25);
  c.beginPath();c.moveTo(24,29);c.lineTo(30,49);c.lineTo(24,45);c.lineTo(18,49);c.fill();
  const bar=5000*a/t.dx;
  c.fillStyle='#ffffffee';c.fillRect(w-bar-27,h-42,bar+18,34);
  c.fillStyle='#153b43';c.fillText('5 km',w-bar/2-18,h-25);
  line(c,[[w-bar-18,h-21],[w-bar-18,h-16],[w-18,h-16],[w-18,h-21]],'#153b43',2);
  const x=(p.x+.5)*a,y=(p.y+.5)*b,sx=x+p.dx*a,sy=y+p.dy*b;
  const angle=Math.atan2(y-sy,x-sx),u=Math.cos(angle),v=Math.sin(angle),mx=x*.6+sx*.4,my=y*.6+sy*.4;
  for(const [col,lw] of [['white',5],['#192c39',2]]){
    line(c,[[sx,sy],[x,y]],col,lw);
    line(c,[[mx-u*7+v*6,my-v*7-u*6],[mx,my],[mx-u*7-v*6,my-v*7+u*6]],col,lw);
  }
  for(const [cx,cy,r,col] of [[sx,sy,4,'white'],[x,y,6,'#ffcd57']]){
    c.beginPath();c.arc(cx,cy,r,0,2*Math.PI);c.fillStyle=col;c.fill();c.strokeStyle='#152f39';c.lineWidth=2;c.stroke();
  }
}
function section(){
  const [c,w,h]=canvas(chart),z=profile.z,cut=z[0]+100+levels[level];
  const top=Math.max(...z)+100,step=Math.ceil((Math.max(cut,top)+25)/400)*100;
  const X=i=>45+i*(w-58)/50,Y=m=>h-32-(h-75)*m/(4*step);
  const keys=[['#647c76','地表'],['#00716a','空気の高度'],['#ad4c29','飽和高度']];
  let cursor=5;c.font='11px system-ui, sans-serif';
  for(const [j,[col,label]] of keys.entries()){
    line(c,[[cursor,13],[cursor+17,13]],col,j===0?5:2,j===2?[4,3]:[]);
    cursor+=22;c.fillStyle='#193b42';c.fillText(label,cursor,17);cursor+=c.measureText(label).width+17;
  }
  c.textAlign='right';c.fillStyle='#496568';c.fillText('m',39,32);
  for(let j=0;j<=4;j++){
    const y=Y(j*step);line(c,[[X(0),y],[X(50),y]],'#dbe5e3',1);c.fillText(j*step,39,y+4);
  }
  c.fillStyle='#cfdbd6';c.beginPath();c.moveTo(X(0),Y(0));
  z.forEach((v,j)=>c.lineTo(X(j),Y(v)));c.lineTo(X(50),Y(0));c.fill();
  line(c,z.map((v,j)=>[X(j),Y(v)]),'#647c76',1.2);
  line(c,z.map((v,j)=>[X(j),Y(v+100)]),'#00716a',2.4);
  line(c,[[X(0),Y(cut)],[X(50),Y(cut)]],'#ad4c29',2,[5,4]);
  c.fillStyle='#496568';
  for(let j=0;j<=5;j++){
    c.textAlign=j===0?'left':j===5?'right':'center';
    line(c,[[X(j*10),Y(0)],[X(j*10),Y(0)+4]],'#758986',1);
    const text=j===0?'風上 5 km':j===5?'終点':(5-j)+'';
    if(w>360||j===0||j===5||j===2||j===3)c.fillText(text,X(j*10),h-12);
  }
}
function matrix(){
  const t=data[region],root=$('matrix');root.replaceChildren();
  const item=(s)=>{const el=document.createElement('span');el.textContent=s;root.append(el)};
  item('m');dirs.forEach(item);
  levels.forEach((lev,l)=>{
    item(lev);dirs.forEach((name,b)=>{
      const el=document.createElement('button'),k=code(t,point,b,l);
      el.title=name+' '+22.5*b+'° / '+lev+' m　'+states[k];el.setAttribute('aria-label',el.title);
      el.setAttribute('aria-pressed',b===wind&&l===level);el.style.background=colors[k];el.textContent=k===2?'●':'';
      el.onclick=()=>{wind=b;level=l;update();root.querySelector('[aria-pressed=true]').focus({preventScroll:true})};
      root.append(el);
    });
  });
}
const pct=n=>n.toLocaleString('ja-JP'),alt=v=>Math.round(v)+' m';
function update(){
  const t=data[region],state=code(t,point);profile=path(t,point,wind);
  const {lat,lon,z}=profile;
  for(const [id,sel] of [['sites',region],['levels',level]])
    [...$(id).children].forEach((e,j)=>e.setAttribute('aria-pressed',j===sel));
  $('wind').selectedIndex=wind;
  $('area').textContent=names[region]+'　'+dirs[wind]+'の風';
  $('coords').textContent='北緯 '+lat.toFixed(5)+'°　東経 '+lon.toFixed(5)+'°';
  $('status').style.background=colors[state];$('status').style.color=state?'#fff':'#122637';$('status').textContent=states[state];
  $('source').textContent=alt(z[0]);$('target').textContent=alt(z[50]);
  const delta=z[50]-z[0];$('rise').textContent=(Math.round(delta)>0?'+':'')+alt(delta);
  $('explain').textContent='飽和高度 '+alt(z[0]+100+levels[level])+'　／　終点の空気の高度 '+alt(z[50]+100)+'。黄丸が終点、白丸が風上の出発点です。';
  let total=0,ref=0;
  for(let i=0;i<t.n;i++){const k=code(t,i);total+=k>0;ref+=k===2}
  $('example').disabled=!ref;
  [...$('pair').children].forEach((e,i)=>e.setAttribute('aria-pressed',wind===[10,14][i]));
  $('pairText').textContent='同じ地点での判定　南西風は'+states[code(t,point,10)]+'、北西風は'+states[code(t,point,14)]+'。';
  $('count').textContent='対象 '+pct(t.n)+' 画素のうち終点条件に該当 '+pct(total)+' 画素、うち再形成 '+pct(ref)+' 画素。';
  matrix();diagram();section();
}
function choose(next=false){
  const t=data[region],k=next?point+1:Math.floor(t.n*.47);
  for(const state of [2,1,0]){
    for(let j=0;j<t.n;j++){
      const i=(k+j)%t.n;if(code(t,i)===state){point=i;return}
    }
  }
}
function comparison(){
  const t=data[region],a=region?10:14,b=region?14:10;
  // The default Sado example coincides with the profile in the order experiment.
  const start=region===1&&level===1?6136:Math.floor(t.n*.47);
  for(let j=0;j<t.n;j++){
    const i=(start+j)%t.n;
    if(code(t,i,a)===2&&code(t,i,b)===1){point=i;wind=a;update();return}
  }
  choose();update();
}
$('comparePoint').onclick=comparison;
[...$('pair').children].forEach((el,i)=>el.onclick=()=>{wind=[10,14][i];update()});
$('example').onclick=()=>{choose(true);update()};
[...$('sites').children].forEach((el,i)=>el.onclick=()=>{if(region!==i){region=i;choose();update()}});
[...$('levels').children].forEach((el,i)=>el.onclick=()=>{level=i;update()});
dirs.forEach((s,i)=>$('wind').add(new Option(s+'　'+22.5*i+'°',i)));
$('wind').onchange=e=>{wind=e.target.selectedIndex;update()};
$('prev').onclick=()=>{wind=(wind+15)%16;update()};
$('next').onclick=()=>{wind=(wind+1)%16;update()};
function pick(e){
  const rect=map.getBoundingClientRect(),t=data[region];
  const a=rect.width/t.cols,b=rect.height/t.rows;
  let best=12**2,idx=-1;
  t.index.forEach((k,i)=>{
    const dist=((k%t.cols+.5)*a-e.clientX+rect.left)**2+((Math.floor(k/t.cols)+.5)*b-e.clientY+rect.top)**2;
    if(dist<best){idx=i;best=dist}
  });
  if(idx>=0){point=idx;update()}
}
// Retain fractional coordinates for dense cells on touch screens and in Chrome.
let down=null;
map.onpointerdown=e=>{if(e.isPrimary&&e.button===0)down=[e.clientX,e.clientY]};
map.onpointercancel=()=>{down=null};
map.onpointerup=e=>{
  if(down&&e.isPrimary&&Math.hypot(e.clientX-down[0],e.clientY-down[1])<10)pick(e);
  down=null;
};
map.onkeydown=e=>{
  const delta={ArrowUp:[0,-1],ArrowRight:[1,0],ArrowDown:[0,1],ArrowLeft:[-1,0]}[e.key];
  if(!delta)return;e.preventDefault();const t=data[region];
  let best=Infinity,idx=-1;
  t.index.forEach((k,i)=>{
    const x=k%t.cols-profile.x,y=Math.floor(k/t.cols)-profile.y,d=x*delta[0]+y*delta[1];
    if(d<=0)return;const metric=d**2+6*(x*delta[1]-y*delta[0])**2;
    if(metric<best){idx=i;best=metric}
  });
  if(idx>=0){point=idx;update()}
};
comparison();
window.addEventListener('resize',()=>{diagram();section()});
</script></html>'''

if __name__ == '__main__':
    build()
