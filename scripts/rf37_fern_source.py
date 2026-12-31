"""Acquire openly archived Japanese fern traits/community data from Figshare.
Nitta et al. 2022, doi:10.1002/ajb2.1848; archive doi:10.6084/m9.figshare.16655263.
Only relevant published files, no unpublished raw locations.
"""
import io, json, hashlib, shutil, tarfile, zipfile
from pathlib import Path
import requests
O=Path("rf37-source");O.mkdir(exist_ok=True)
url="https://api.figshare.com/v2/articles/16655263"
wanted=("japan_ferns_traits_lucid","japan_ferns_comm_full","japan_ferns_shape_full","japan_ferns_occ_summary","green_list","greenlist","readme_data","trait","japan_ferns_comm","japan_ferns_inext")
S=requests.Session()
def get(url,path,md5=None):
    with S.get(url,stream=True,timeout=(30,300)) as r:
        r.raise_for_status()
        with open(path,"wb") as f:
            for c in r.iter_content(2**20):f.write(c)
    h=hashlib.md5(path.read_bytes()).hexdigest()
    if md5:assert h==md5,(path,h,md5)
    return h
def relevant(name):
    n=Path(name).name.lower()
    return any(k in n for k in wanted) and n.endswith((".csv",".tsv",".txt",".md",".gpkg",".rds",".xlsx"))
def unpack(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if relevant(n):
                    with z.open(n) as a,open(O/Path(n).name,"wb") as b:shutil.copyfileobj(a,b)
            for n in z.namelist():
                if n.endswith((".zip",".tar.gz",".tgz")) and "data" in n.lower():
                    p=Path("tmp_archive")/Path(n).name;p.parent.mkdir(exist_ok=True)
                    with z.open(n) as a,open(p,"wb") as b:shutil.copyfileobj(a,b)
                    unpack(p);p.unlink()
    elif tarfile.is_tarfile(path):
        with tarfile.open(path) as z:
            for m in z.getmembers():
                if m.isfile() and relevant(m.name):
                    with z.extractfile(m) as a,open(O/Path(m.name).name,"wb") as b:shutil.copyfileobj(a,b)
meta=S.get(url,timeout=60);meta.raise_for_status();meta=meta.json()
print("ARTICLE",meta.get("title"),meta.get("doi"),meta.get("license"),flush=True)
print("FILES",[(x["name"],x.get("size"),x.get("id")) for x in meta["files"]],flush=True)
(O/"source_metadata.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False))
hashes=[]
for x in meta["files"]:
    n=x["name"];archive=n.lower().endswith((".zip",".tar.gz",".tgz"))
    if not relevant(n) and not (archive and ("data" in n.lower() or len(meta["files"])==1)):continue
    p=Path("tmp_archive")/Path(n).name;p.parent.mkdir(exist_ok=True)
    md5=get(x["downloadUrl"] if "downloadUrl" in x else x["download_url"],p,x.get("computed_md5") or x.get("supplied_md5"))
    hashes.append(dict(name=n,id=x.get("id"),md5=md5,bytes=p.stat().st_size))
    if archive:unpack(p)
    else:shutil.copyfile(p,O/Path(n).name)
    p.unlink()
(O/"download_manifest.json").write_text(json.dumps(hashes,indent=2))
print("EXTRACTED",[(x.name,x.stat().st_size) for x in O.iterdir()],flush=True)
assert any("trait" in x.name.lower() and x.suffix==".csv" for x in O.iterdir()),"no trait CSV extracted"
