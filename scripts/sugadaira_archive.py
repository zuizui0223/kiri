import io
import zipfile
import requests
a=requests.get('https://api.figshare.com/v2/articles/28216607',timeout=30)
a.raise_for_status()
for f in a.json()['files']:
    print('FIGSHARE',f['name'],f['size'],flush=True)
for f in a.json()['files']:
    if f['name']=='SRS1.zip':
        r=requests.get(f['downloadUrl'] if 'downloadUrl' in f else f['download_url'],timeout=90)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            print('MEMBERS',z.namelist()[:150])
            import xml.etree.ElementTree as ET
            dat=z.read('SRS1-WD20101004-20240808.dat')
            print('SAMPLE',dat[:1000])
            meta=zipfile.ZipFile(io.BytesIO(z.read('SRS1-WD-meta.docx')))
            print('META',' '.join(ET.fromstring(meta.read('word/document.xml')).itertext())[:10000])
