"""Check required 3-degree WorldCover objects and record coverage without filling absent maps."""
import json,xml.etree.ElementTree as ET,requests,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from scripts.global_tile_pilot import urls
bucket='https://esa-worldcover.s3.eu-central-1.amazonaws.com/'
def inventory():
    keys=set()
    query={'list-type':'2','prefix':'v200/2021/map/'}
    while True:
        r=requests.get(bucket,params=query,timeout=60)
        r.raise_for_status()
        doc=ET.fromstring(r.content)
        keys.update(bucket+k.text for k in doc.findall('.//{*}Key'))
        if doc.findtext('{*}IsTruncated')=='false':break
        query['continuation-token']=doc.findtext('{*}NextContinuationToken')
        assert query['continuation-token']
    assert len(keys)>1000 and urls(130,30)[1] in keys
    return keys
def probe(url):
    for i in range(3):
        try:
            r=requests.head(url,timeout=20)
            if r.status_code==200 and int(r.headers.get('Content-Length',0))>0:return 'available'
            if r.status_code==404:return 'not_listed'
            if r.status_code==403:return 'forbidden'
        except requests.RequestException:pass
        time.sleep(i+1)
    return 'unknown'
def main():
    terrain=Path('global/terrain.jsonl')
    required=sorted({urls(r['west'],r['south'])[1] for r in map(json.loads,terrain.open()) if r['mountain']})
    try:
        keys=inventory()
        states={k:('available' if k in keys else 'not_listed') for k in required}
        source='listing'
    except Exception as e:
        print('Falling back to HEAD',str(e)[:200])
        with ThreadPoolExecutor(8) as pool:states=dict(zip(required,pool.map(probe,required)))
        source='head'
    print({k:list(states.values()).count(k) for k in set(states.values())},source)
    assert states[urls(130,30)[1]]=='available'
    Path('cover.json').write_text(json.dumps(dict(source=source,tiles={k.split('_')[-2]:v for k,v in states.items()}),indent=1))
if __name__=='__main__':main()
