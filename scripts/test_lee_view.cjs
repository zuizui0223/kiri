// Verify the standalone page's CPU geometry, picking and indicator readouts.
// Usage: node scripts/test_lee_view.cjs [--preview]
const fs = require('node:fs');
const assert = require('node:assert/strict');
const {createCanvas} = require('@napi-rs/canvas');
const html = fs.readFileSync('Kiri_Lee.html', 'utf8');
const controls = {};
const document = {
  getElementById(k) {
    return controls[k] ??= {
      style: {}, selectedIndex:k==='week'?1:0, selectedOptions:[{text:'test'}],
      value:k==='angle'?-25:3, setAttribute(){}, add(){}
    };
  }
};
const canvas = createCanvas(1080,704);
controls.map = canvas;
function Option() {}
canvas.addEventListener = (name, f) => { canvas[name] = f; };
canvas.getBoundingClientRect = () => ({left:0,top:0,width:canvas.width,height:canvas.height});
const preview = name => {
  if(process.argv.includes('--preview'))fs.writeFileSync(name+'.png',canvas.toBuffer('image/png'));
};
eval(html.split('<script>')[1].split('</script>')[0] + `
assert.equal(fields.length,17);
preview('lee_relief');
let cases=0, lowCount=0, overCount=0;
for(let s=0;s<2;s++)for(let t=0;t<2;t++)for(let j=0;j<fields.length;j++){
  el('site').selectedIndex=s;
  el('week').selectedIndex=t;
  el('metric').selectedIndex=j;
  oblique=true;
  load();
  for(let mode of ['relief','flat']){
    if(mode==='flat')el(mode).onclick();
    assert(hit.filter(k=>k>=0).length>10000);
    assert(pick>=0 && ds[ix].length===region.w*region.h && Number.isFinite(xx[pick]));
    assert(!el('number').textContent.includes('NaN'));
    assert(!el('all').innerHTML.includes('NaN'));
    assert.equal(el('cold').textContent.length>0,t===0);
    if(s===1&&t===1&&j===idx.reformed_share&&mode==='flat') preview('lee_flat');
    cases++;
  }
  const den=denKeys[j];
  if(den!==-1) {
    const small=ds[den].findIndex((n,k)=>n>0 && n<5 && ds[j][k]!==q);
    if(small>=0){
      focusPoint(small);
      assert(missing(j,small));
      assert.equal(el('number').textContent,'—');
      assert(el('den').textContent.includes('5時点未満'));
      assert(!missing(den,small));
      lowCount++;
    }
  }
  const aboveCap=ds[j].findIndex((n,k)=>!missing(j,k)&&val(j,k)>fields[j][4]);
  if(aboveCap>=0){
    focusPoint(aboveCap);
    assert(parseFloat(el('number').textContent)>fields[j][4]);
    overCount++;
  }
  const visible=ds[j].findIndex((n,k)=>!missing(j,k));
  assert(visible>=0);
  focusPoint(visible);
  assert.equal(parseFloat(el('number').textContent),val(j,visible));
}
assert(lowCount>0 && overCount>0);
el('relief').onclick();
el('angle').value=80;el('scale').value=6;draw();
let before=pick,pt=hit.findIndex(k=>k>=0&&k!==pick&&Math.abs(xx[k]-W/2)>70&&Math.abs(yy[k]-H/2)<120);
assert(pt>=0);
cv.click({clientX:pt%W+.5,clientY:Math.floor(pt/W)+.5});
assert(pick!==before && pick===hit[pt]);
el('reset').onclick();
console.log(cases,'panels;',lowCount,'low denominator checks;',overCount,'over-scale readouts; rotation, picking and reset passed');
`);
