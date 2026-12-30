from playwright.sync_api import sync_playwright
import re,json,time
from pathlib import Path
out=Path('out')
out.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True)
    page=browser.new_page()
    page.on('response',lambda r:print('REPORT source',r.status,r.url[:170]) if r.request.resource_type in ['xhr','fetch'] else None)
    for b in [761,763,741,771,752]:
        page.goto('https://www2.thr.mlit.go.jp/yamagata/road/weather_list.html?bur='+str(b),wait_until='domcontentloaded')
        page.wait_for_timeout(3200)
        rows=page.locator('tr').evaluate_all("els=>els.map(el=>Array.from(el.cells,c=>c.innerText.trim()))")
        print('REPORT',b,len(rows),str(rows[:2])[:300],page.locator('body').inner_text()[:100],flush=True)
        (out/f'{b}.json').write_text(json.dumps(rows,ensure_ascii=False))
    browser.close()
