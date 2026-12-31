"""RF37B open measured physiology source inventory; no values imputed.
Nitta et al. 2021 (Moorea), doi:10.1007/s10265-021-01318-z.
The occurrence compilation used in RF37 is Japanese and taxon overlap
alone does not demonstrate transfer of physiological measurements.
"""
from pathlib import Path
import json,hashlib,io,zipfile,tarfile,re
import requests,pandas as pd
O=Path('rf37-physio'); O.mkdir(exist_ok=True)
S=requests.Session()
url="https://api.figshare.com/v2/articles/14184572"
r=S.get(url,timeout=60);r.raise_for_status();meta=r.json()
(O/'metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
print("ARTICLE",meta.get('title'),meta.get('doi'),flush=True)
taxa=pd.read_csv("rf37-source/japan_ferns_traits_lucid.csv").taxon
# Exact taxon labels normalized only; subsp/var not merged indiscriminately.
jp=set(taxa.str.replace("_"," ").str.lower())
files=[];rows=[]
def inspect(name,raw):
    if name.lower().endswith((".zip",".tgz",".tar.gz")):
        if zipfile.is_zipfile(io.BytesIO(raw)):
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                for n in z.namelist():
                    if not n.endswith("/") and not n.startswith("__MACOSX/"):
                        inspect(n,z.read(n))
        else:
            with tarfile.open(fileobj=io.BytesIO(raw)) as z:
                for m in z.getmembers():
                    if m.isfile():inspect(m.name,z.extractfile(m).read())
        return
    rec=dict(name=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    files.append(rec)
    if not name.lower().endswith((".csv",".tsv",".txt")):return
    try:d=pd.read_csv(io.BytesIO(raw),sep="\t" if name.endswith(".tsv") else ",",low_memory=False)
    except Exception:return
    rec["rows"]=len(d);rec["columns"]="|".join(d.columns.astype(str))
    # Publish only column metadata and overlaps, not occurrence locations.
    for col in d:
        if re.search(r"species|taxon|sp_name|scientific",str(col),re.I):
            vals=sorted(set(d[col].dropna().astype(str)))
            for val in vals[:1000]:
                n=re.sub(r"\s+"," ",val.replace("_"," ").strip().lower())
                if n in jp:rows.append(dict(file=name,column=col,source_label=val,japan_exact_match=n,records=int((d[col].astype(str)==val).sum())))
for f in meta['files']:
    print("FILE",f['name'],f.get('size'),flush=True)
    if f.get('size',0)>200_000_000:raise ValueError("unexpected very large source")
    r=S.get(f['download_url'],timeout=180);r.raise_for_status();raw=r.content
    h=hashlib.md5(raw).hexdigest()
    assert h==(f.get('computed_md5') or f.get('supplied_md5')),(f['name'],h)
    inspect(f['name'],raw)
pd.DataFrame(files).to_csv(O/'source_inventory.csv',index=False)
pd.DataFrame(rows,columns=['file','column','source_label','japan_exact_match','records']).to_csv(O/'exact_label_overlap.csv',index=False)
print(pd.DataFrame(files).to_string(index=False),flush=True)
print(pd.DataFrame(rows).to_string(index=False),flush=True)
