import collections,csv,datetime as dt,hashlib,io,json,subprocess,tarfile,urllib.request
from pathlib import Path
PAIR={'Kuju_50201_50203':('50201','50203'),'Aso_50301_50302':('50301','50302')}
BASE='https://api.github.com/repos/zuizui0223/kiri/releases/tags/cams-202612'
assets=json.load(urllib.request.urlopen(BASE,timeout=18))['assets']
kept=collections.defaultdict(dict); seen=collections.defaultdict(set)
audit=[]
for a in assets:
    if not a['name'].endswith('.tar'):continue
    q=subprocess.run(['curl','-fsSL','--retry','1','--max-time','15',a['browser_download_url']],capture_output=True)
    if q.returncode:
        audit.append(dict(asset=a['name'],fetched_utc=a['created_at'],sha256=a['digest'],status='unavailable'))
        continue
    raw=q.stdout
    if a.get('digest')!='sha256:'+hashlib.sha256(raw).hexdigest():raise ValueError('digest mismatch')
    f=tarfile.open(fileobj=io.BytesIO(raw))
    paths={x.name.removeprefix('./') for x in f.getmembers() if x.isfile()}
    audit.append(dict(asset=a['name'],fetched_utc=a['created_at'],sha256=a['digest'],images=sum(p.endswith('.jpg') for p in paths)))
    for p in f.getmembers():
        if not p.name.endswith('.csv'):continue
        for x in csv.DictReader(io.TextIOWrapper(f.extractfile(p))):
            vc=x['vc']; ts=x.get('shot','')
            if vc not in {v for s in PAIR.values() for v in s} or x['status']!='ok' or len(ts)!=14:continue
            seen[vc].add(ts[:11])
            name=f"img/{x['cam']}/{ts[:8]}/{ts}.jpg"
            if name not in paths:continue
            kept[vc][ts[:11]]=dict(camera=vc,jst=ts,jpeg_in_tar=name,asset=a['name'])
reports=[]
for k,(l,r) in PAIR.items():
    both=sorted(kept[l].keys() & kept[r].keys())
    reports.append(dict(pair=k,common_metric_bins=len(seen[l]&seen[r]),common_photo_bins=len(both)))
    with open(f'out/camera_review_{k}_v0.1.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['bin_jst','photo_left_jst','photo_right_jst','left_archive','right_archive','left_jpeg_path','right_jpeg_path','left_label','right_label','notes'])
        for key in both:
            a,b=kept[l][key],kept[r][key]
            w.writerow([key,a['jst'],b['jst'],a['asset'],b['asset'],a['jpeg_in_tar'],b['jpeg_in_tar'],'not_reviewed','not_reviewed','confirm landmark distance and sky/light first'])
out=dict(archives=audit,pairs=reports,caveat='Paired ten-minute bins, not exact simultaneous timestamps. Presence of JPEG is not a fog or immersion label.')
Path('out/camera_archive_inventory_v0.1.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps(out,ensure_ascii=False))
