"""Preserve intact GitHub Actions ZIPs inside uncompressed ZIPs on an unpublished draft."""
import json,hashlib,subprocess,os,zipfile,pathlib,concurrent.futures
from pathlib import Path
REPO="zuizui0223/kiri"
runs=[49572238577,49666788275,49668750449,49671308623,49671755730,49678210143,49687378890]
def api(path,*args):
    return json.loads(subprocess.check_output(['gh','api',f'repos/{REPO}/'+path,*args]))
def sha(p):
    with open(p,'rb') as f:return 'sha256:'+hashlib.file_digest(f,'sha256').hexdigest()
def download(a):
    p=Path(str(a['id'])+'.zip')
    for attempt in range(3):
        with p.open('wb') as f:
            result=subprocess.run(['gh','api',f"repos/{REPO}/actions/artifacts/{a['id']}/zip"],stdout=f)
        if not result.returncode and p.stat().st_size==a['size_in_bytes'] and sha(p)==a['digest']:break
    else:raise ValueError(a['id'])
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        a['tifs']=[n for n in z.namelist() if n.endswith('.tif')]
    return p
def main():
    assert os.environ['GITHUB_REPOSITORY']==REPO
    rows=[]
    for r in runs:
        group=api(f'actions/runs/{r}/artifacts?per_page=100','--paginate','--slurp')
        aa=[item for page in group for item in page['artifacts']]
        assert len(aa)==len(set(x['id'] for x in aa))==group[0]['total_count']>0
        print(r,len(aa),sum(a['size_in_bytes'] for a in aa),flush=True)
        for a in aa:
            assert a['digest'].startswith('sha256:') and not a['expired']
            rows.append(dict(run=r,**{k:a[k] for k in ('id','name','size_in_bytes','digest','expires_at')}))
    assert sum(a['size_in_bytes'] for a in rows)<10_000_000_000
    with concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(download,rows))
    assets=[]
    for r in runs:
        group=[a for a in rows if a['run']==r]
        idx=0
        while group:
            idx+=1
            name=f'kiri-{r}-{idx:02}.zip'
            with zipfile.ZipFile(name,'w',compression=zipfile.ZIP_STORED) as z:
                while group and z.fp.tell()+group[0]['size_in_bytes']<1_000_000_000:
                    a=group.pop(0);a['archive']=name
                    p=Path(str(a['id'])+'.zip')
                    z.write(p);p.unlink()
                assert z.namelist()
            assert Path(name).stat().st_size<1_000_000_000
            assets.append(name)
    Path('inventory.json').write_text(json.dumps(rows,indent=1))
    assets.append('inventory.json')
    Path('SHA256SUMS').write_text(''.join(sha(p)[7:]+'  '+p+'\n' for p in assets))
    assets.append('SHA256SUMS')
    tag='mci-preservation-'+os.environ['GITHUB_RUN_ID']
    draft=api('releases','-f','tag_name='+tag,'-f','target_commitish='+os.environ['GITHUB_SHA'],'-F','draft=true','-F','prerelease=true','-f','name=Kiri MCI internal preservation — pre-freeze sources','-f','body=Internal backup only. Mixed processing stages and partial runs. Not a global release. Verify SHA256SUMS and inventory.json before reuse.')
    assert draft['draft']
    print('DRAFT',draft['id'],draft['html_url'],flush=True)
    for p in assets:
        digest=sha(p)
        upload=draft['upload_url'].split('{')[0]+'?name='+p
        assert upload.startswith('https://uploads.github.com/repos/'+REPO+'/releases/')
        res=json.loads(subprocess.check_output(['gh','api',upload,'-X','POST','-H','Content-Type: application/octet-stream','--input',p]))
        assert res['state']=='uploaded' and res['digest']==digest
        print('verified',p,res['size'],digest,flush=True)
    end=api('releases/'+str(draft['id']))
    assert end['draft'] and set(assets)==set(a['name'] for a in end['assets'])
    print('SUCCESS',len(rows),sum(a['size_in_bytes'] for a in rows),len(assets),flush=True)
if __name__=='__main__':main()
