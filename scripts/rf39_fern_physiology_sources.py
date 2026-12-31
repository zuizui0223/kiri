"""Audit new independent public fern trait sources; exact binomial matching only."""
import io,json,re,zipfile,subprocess
from pathlib import Path
import pandas as pd, numpy as np, requests
O=Path("rf39c");O.mkdir(exist_ok=True)
T=pd.read_csv("prep/traits.csv",index_col=0)
Z=np.load("prep/choices.npz");counts=pd.Series(Z["J"]).value_counts()
keys={a.replace("_"," ").casefold():a for a in T.index}
session=requests.Session();session.headers["User-Agent"]="Kiri research data audit (public datasets)"
def download(url):
    r=session.get(url,timeout=120);r.raise_for_status();return r.content
def match(a):
    # Case-insensitive exact genus + species token pair; no genus extrapolation,
    # synonym resolution or assumed measurements. Record raw value for review.
    z=re.findall(r"\b[A-Za-z][A-Za-z-]+\s+[a-z][a-z-]+\b",str(a))
    z+= [str(a).replace("_"," ")]
    return sorted({keys[b.casefold()] for b in z if b.casefold() in keys})
inventory=[];matches=[];errors=[]
def add_table(d,source,file,sheet):
    inventory.append(dict(source=source,file=file,sheet=sheet,rows=len(d),cols=len(d.columns),headings=" | ".join(map(str,d.columns))[:3000]))
    for col in range(len(d.columns)):
        v=d.iloc[:,col]
        for row,val in v.items():
            if not isinstance(val,str):continue
            for name in match(val):matches.append(dict(source=source,file=file,sheet=sheet,row=str(row),col=str(d.columns[col]),raw=val,taxon=name,choice_sets=int(counts.get(T.index.get_loc(name),0))))
def inspect_file(name,b,source,depth=0):
    if depth>2:return
    path=O/(source+"-"+Path(name).name);path.write_bytes(b)
    try:
        suf=Path(name).suffix.lower()
        if suf==".zip":
            with zipfile.ZipFile(io.BytesIO(b)) as z:
                for f in z.infolist():
                    if not f.is_dir() and f.file_size<100_000_000 and Path(f.filename).suffix.lower() in [".xlsx",".xls",".csv",".tsv",".txt",".doc",".docx",".zip"]:inspect_file(f.filename,z.read(f),source,depth+1)
        elif suf in [".xlsx",".xls"]:
            for sheet,d in pd.read_excel(io.BytesIO(b),sheet_name=None,header=None).items():add_table(d,source,name,sheet)
        elif suf in [".csv",".tsv"]:
            for enc in ["utf-8-sig","gb18030","latin1"]:
                try:d=pd.read_csv(io.BytesIO(b),sep=None,engine="python",encoding=enc,header=None,on_bad_lines="skip");break
                except Exception:pass
            add_table(d,source,name,"table")
        elif suf==".docx":
            from docx import Document
            for i,tab in enumerate(Document(io.BytesIO(b)).tables):add_table(pd.DataFrame([[x.text for x in row.cells] for row in tab.rows]),source,name,str(i))
        elif suf==".doc":
            q=subprocess.run(["antiword","-w","0",str(path)],capture_output=True,text=True,check=True)
            (O/(source+"-converted.txt")).write_text(q.stdout)
            add_table(pd.DataFrame({"line":q.stdout.splitlines()}),source,name,"text")
        elif suf==".txt":add_table(pd.DataFrame({"line":b.decode("utf-8",errors="replace").splitlines()}),source,name,"text")
        else:inventory.append(dict(source=source,file=name,sheet="unparsed",rows=0,cols=0,headings=""))
    except Exception as e:errors.append(dict(source=source,file=name,error=str(e)))
def zenodo():
    m=session.get("https://zenodo.org/api/records/3987671",timeout=90);m.raise_for_status();q=m.json()
    (O/"zenodo_metadata.json").write_text(json.dumps(q,indent=2,ensure_ascii=False))
    for f in q["files"]:
        if f.get("size",0)>100_000_000:continue
        print("zenodo",f["key"],f.get("size"),flush=True);inspect_file(f["key"],download(f["links"]["self"]),"zenodo345")
def plos():
    url="https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0084682.s001"
    b=download(url)
    if b[:2]==b"PK":name="supplement.docx"
    elif b[:8]==bytes.fromhex("d0cf11e0a1b11ae1"):name="supplement.doc"
    else:raise ValueError("unknown PLOS supplement format "+str(b[:50]))
    inspect_file(name,b,"plos30")
def mendeley():
    url="https://data.mendeley.com/public-api/datasets/zkffg6486k/files?version=1"
    q=session.get(url,timeout=90);q.raise_for_status();d=q.json()
    (O/"mendeley_metadata.json").write_text(json.dumps(d,indent=2,ensure_ascii=False))
    files=d if isinstance(d,list) else d.get("files",[])
    for f in files:
        name=f.get("filename",f.get("name","unknown"))
        link=(f.get("content_details") or {}).get("download_url") or f.get("download_url")
        if link:inspect_file(name,download(link),"mendeley19")
    if not files:raise ValueError("no file list")
for func in [zenodo,plos,mendeley]:
    try:func()
    except Exception as e:errors.append(dict(source=func.__name__,error=str(e)))
pd.DataFrame(inventory).to_csv(O/"file_inventory.csv",index=False)
M=pd.DataFrame(matches,columns=["source","file","sheet","row","col","raw","taxon","choice_sets"]);M.to_csv(O/"exact_matches.csv",index=False)
S=M.groupby(["source","taxon"]).choice_sets.max().reset_index()
S.to_csv(O/"exact_taxa.csv",index=False)
R=S.groupby("source").agg(exact_taxa=("taxon","size"),taxa_in_panel=("choice_sets",lambda x:(x>0).sum()),choice_sets=("choice_sets","sum")).reset_index()
R.to_csv(O/"coverage.csv",index=False)
(O/"decision.json").write_text(json.dumps(dict(sources=["10.5281/zenodo.3987671","10.1371/journal.pone.0084682","10.17632/zkffg6486k.1"],errors=errors,coverage=R.to_dict("records"),caution="Exact name overlap is not evidence of populated physiological measurements. Review original sheet columns and measurement stage before model inclusion. No product change."),indent=2))
print(R.to_string(index=False),errors,flush=True)
