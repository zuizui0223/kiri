"""Smoke-test the generated wind viewer in Chrome and export two screenshots."""
import hashlib
import shutil
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from scripts.lee_common_air import paths
from scripts.lee_terrain import TILES, targets


def check(page):
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto(Path('dist/Kiri_Wind.html').resolve().as_uri())
    assert not errors, errors
    page.wait_for_function('document.getElementById("status").textContent.length>0')
    assert page.evaluate('[region,wind,level,point]')==[1,10,1,6136]
    page.evaluate('document.fonts.ready.then(() => true)')
    out = Path('work/preview')
    out.mkdir(parents=True, exist_ok=True)
    for label, width, height in [('desktop', 1250, 980), ('mobile', 390, 850)]:
        page.set_viewport_size({'width': width, 'height': height})
        page.evaluate('() => {diagram(); section()}')
        assert page.evaluate('document.documentElement.scrollWidth') <= width, label
        page.screenshot(path=str(out / (label+'.png')), full_page=True)
        page.locator('#pair button').nth(1).click()
        assert page.evaluate('[point,wind,code(data[region],point)]')==[6136,14,1]
        page.locator('#pair button').nth(0).click()
        assert page.evaluate('[point,wind,code(data[region],point)]')==[6136,10,2]
        page.evaluate('window.scrollTo(0,0)')
    page.set_viewport_size({'width': 1250, 'height': 980})
    page.evaluate('() => {diagram(); section()}')
    for n, tile in enumerate(TILES):
        page.locator('#sites button').nth(n).click()
        assert page.evaluate('region') == n
        with np.load(f'lee_cross/wind/{tile}.npz') as f:
            a = f['state']
        s = targets(tile)
        shape = s['r'].shape
        idx = np.arange(12, len(s['r']), 431)
        for k, v in s.items():
            if v.shape == shape:
                s[k] = v[idx]
        for b in range(16):
            check_z = page.evaluate('([idx,b])=>idx.map(i=>path(data[region],i,b).z)',
                                    [idx.tolist(), b])
            np.testing.assert_allclose(check_z, paths(s, 22.5*b), atol=1.e-6, rtol=0.)
        js = page.evaluate("""async () => {
            const t=data[region],arr=new Uint8Array(t.n*48);
            for(let b=0;b<16;b++) for(let l=0;l<3;l++) {
                wind=b; level=l; update();
                const count=[0,0,0];
                for(let i=0;i<t.n;i++){
                    const k=code(t,i,b,l);arr[(b*3+l)*t.n+i]=k;count[k]++;
                }
                const text=$('count').textContent;
                if(!text.includes(pct(count[1]+count[2])) || !text.includes(pct(count[2])))throw Error(text);
                if($('status').textContent!==states[code(t,point)])throw Error('state');
            }
            const hash=await crypto.subtle.digest('SHA-256',arr);
            return Array.from(new Uint8Array(hash)).map(k=>k.toString(16).padStart(2,'0')).join('');
        }""")
        assert js == hashlib.sha256(a.tobytes()).hexdigest()
        page.locator('#matrix button').nth(15).click()
        assert page.evaluate('[wind,level]') == [15, 0]
        page.locator('#next').click()
        assert page.evaluate('wind') == 0
        page.locator('#prev').click()
        assert page.evaluate('wind') == 15
        page.locator('#levels button').nth(1).click()
        assert page.evaluate('level') == 1
        page.locator('#wind').select_option('10')
        assert page.evaluate('wind') == 10
        page.locator('#example').click()
        assert page.evaluate('code(data[region],point)') == 2
        page.locator('#map').scroll_into_view_if_needed()
        xx, yy = page.evaluate("""()=>{
            const p=path(data[region],1200,wind),t=data[region],rect=map.getBoundingClientRect();
            return [rect.left+(p.x+.5)/t.cols*rect.width,rect.top+(p.y+.5)/t.rows*rect.height];
        }""")
        # The center is an integer screen position at desktop resolution after rounding.
        page.mouse.click(round(xx),round(yy))
        assert page.evaluate('point') == 1200,(xx,yy,page.evaluate('point'))
        page.mouse.click(xx, yy)
        assert page.evaluate('point') == 1200,(xx,yy,page.evaluate('point'))
        page.locator('#map').press('ArrowLeft')
        assert page.evaluate('point') != 1200
        print(tile, a.size, 'codes and', len(idx)*16, 'profiles verified in Chrome')
    assert not errors, errors


if __name__ == '__main__':
    with sync_playwright() as p:
        chrome = shutil.which('google-chrome') or shutil.which('google-chrome-stable')
        if not chrome:
            raise RuntimeError('Google Chrome is required for the browser test')
        browser = p.chromium.launch(executable_path=chrome, headless=True)
        try:
            check(browser.new_page(viewport={'width': 1250, 'height': 980}))
        finally:
            browser.close()
