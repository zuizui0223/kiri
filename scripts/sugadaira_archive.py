import io
import zipfile
import requests
a=requests.get('https://api.figshare.com/v2/articles/28216607',timeout=30)
a.raise_for_status()
for f in a.json()['files']:
    print('FIGSHARE',f['name'],f['size'],flush=True)
for f in a.json()['files']:
    if f['name'].lower().endswith('.zip') and f['size'] < 200_000_000:
        r=requests.get(f['downloadUrl'] if 'downloadUrl' in f else f['download_url'],timeout=90)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            print('MEMBERS',z.namelist()[:150])
