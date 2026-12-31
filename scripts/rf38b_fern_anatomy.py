"""RF38B Japanese fern anatomy source acquisition (Hanba et al. 2023).
Use public article supplementary table; no inferred drought tolerances.
"""
from pathlib import Path
import io,zipfile,hashlib,json,re
import requests,pandas as pd
from docx import Document
O=Path("rf38b");O.mkdir(exist_ok=True)
F="mcad025_suppl_supplementary_data.docx"
URLS=[
      "https://oup.silverchair-cdn.com/oup/backfile/Content_public/Journal/aob/131/3/10.1093_aob_mcad025/2/mcad025_suppl_supplementary_data.docx?Expires=2147483647&Key-Pair-Id=APKAIE5G5CRDK6RD3PGA&Signature=Gnd79A9VcRhJAli7KgXRzqGg4kGLjvt9Hi1FO4A6Ou8asSWFv1pBX-9dzfGtxsJaGdjYQkQFFlyLWvVCSZ60GsrM~fHkbM5VTwPLZxOCNtSwXUhefT5k2BpoXUHArzpyxyjs4Ote0xK7k3GMn586CXL1kFN-QmmBjjyEjWTOjjDqAh4sM-AwArIiuMkNeXnQJI4qJ3cvN4xO18c7bUe7FA6UDj82B6UW03fGqF-M6RApnvDPwt72KoHS40699FoBkap9QqmF3PQ-HqriqxyXbLIFyOKwvnWRQCSKYD~Ehlt6GhtV9mEgJ322IS-d~gDg4cocGY0g~yIrr4w1O-pioQ__",
      "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10072100/supplementaryFiles",
      "https://pmc.ncbi.nlm.nih.gov/articles/instance/10072100/bin/"+F,
      "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10072100/bin/"+F]
raw=None;source=None;errs=[]
for url in URLS:
    try:
        r=requests.get(url,timeout=90);r.raise_for_status()
        z=zipfile.ZipFile(io.BytesIO(r.content))
        if "word/document.xml" in z.namelist():raw=r.content
        else:
            name=next(n for n in z.namelist() if n.lower().endswith(".docx") and "supplementary_data" in n.lower())
            raw=z.read(name)
        assert "word/document.xml" in zipfile.ZipFile(io.BytesIO(raw)).namelist()
        source=url;break
    except Exception as e:errs.append([url,str(e)[:200]]);print("retry",errs[-1],flush=True)
if raw is None:
    (O/"decision.json").write_text(json.dumps({"status":"not acquired","doi":"10.1093/aob/mcad025","errors":errs},indent=2))
    raise RuntimeError("could not retrieve public supplement")
doc=Document(io.BytesIO(raw));tables=[]
# Exact normalized scientific-name matches; no fuzzy matches or expansion
# of taxonomic synonyms (author-supplied names stay in raw tables).
T=pd.read_csv("rf37-source/japan_ferns_traits_lucid.csv")
names={v.replace("_"," ").lower():v for v in T.taxon}
C=pd.read_csv("rf37-source/japan_ferns_comm_full.csv").set_index("grids")
matches=[]
def norm(s):return re.sub(r"\s+"," ",s.strip().lower())
for i,t in enumerate(doc.tables):
    rows=[[c.text.strip() for c in row.cells] for row in t.rows]
    df=pd.DataFrame(rows);df.to_csv(O/f"table_{i}.csv",header=False,index=False)
    tables.append(dict(table=i,rows=len(rows),cols=len(rows[0]),first_rows=rows[:3]))
    for j,row in enumerate(rows):
        for k,cell in enumerate(row):
            s=norm(cell)
            # Exact scientific label (case/spacing only); do not use binomial
            # prefixes because Japanese named varieties cannot be assumed equal.
            if s in names:
                n=names[s];matches.append(dict(table=i,row=j,col=k,source_label=cell,taxon=n,japan_occurrence_grids=int(C[n].sum()) if n in C else 0))
    print("TABLE",i,len(rows),len(rows[0]),"HEAD",rows[:3],flush=True)
M=pd.DataFrame(matches,columns=["table","row","col","source_label","taxon","japan_occurrence_grids"]);M.to_csv(O/"exact_taxon_matches.csv",index=False)
print("matched",M.groupby("table").taxon.nunique().to_dict(),flush=True)
(O/"decision.json").write_text(json.dumps(dict(status="acquired",doi="10.1093/aob/mcad025",source=source,sha256=hashlib.sha256(raw).hexdigest(),tables=tables,exact_taxa=int(M.taxon.nunique()),limitations="Published anatomy traits, not desiccation tolerance; exact-name match initially, no synonym imputation."),ensure_ascii=False,indent=2))
