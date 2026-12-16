// Test the self-contained viewer's data, projection, pick map, and controls with a CPU canvas.
const fs=require('node:fs'),assert=require('node:assert/strict'),{createCanvas}=require('@napi-rs/canvas');
const html=fs.readFileSync('Kiri_Mountains.html','utf8');
const controls={};
const document={getElementById(k){return controls[k]??={style:{},selectedIndex:k==='week'?1:0,selectedOptions:[{text:'test'}],value:k==='angle'?-25:3,setAttribute(){},add(){}}}};
const canvas=createCanvas(1080,704);controls.map=canvas;
function Option(){};
canvas.addEventListener=(name,f)=>{canvas[name]=f};
canvas.getBoundingClientRect=()=>({left:0,top:0,width:canvas.width,height:canvas.height});
const saveViewPreview=name=>{if(process.argv.includes('--preview'))fs.writeFileSync(name+'.png',canvas.toBuffer('image/png'))};
eval(html.split('<script>')[1].split('</script>')[0]+`
saveViewPreview('map_relief');
let cases=0;
for(let s=0;s<2;s++)for(let t=0;t<2;t++)for(let j=0;j<12;j++){
 el('site').selectedIndex=s;el('week').selectedIndex=t;el('metric').selectedIndex=j;load();
 for(let mode of ['flat','relief']){
    el(mode).onclick();
    assert(hit.filter(k=>k>=0).length>10000 && pick>=0 && ds[ix].length===region.w*region.h && Number.isFinite(xx[pick]));
    assert(!el('number').textContent.includes('NaN'));
    if(s===1&&t===1&&j===1&&mode==='flat')saveViewPreview('map_flat');
    cases++;
 }
}
el('angle').value=80;el('scale').value=6;draw();
let before=pick,pt=hit.findIndex(k=>k>=0&&k!==pick&&Math.abs(xx[k]-W/2)>70&&Math.abs(yy[k]-H/2)<120);
assert(pt>=0);cv.click({clientX:pt%W+.5,clientY:Math.floor(pt/W)+.5});assert(pick!==before&&pick===hit[pt]);el('reset').onclick();
console.log(cases,'panels; rotation, picking and reset passed');
`);
