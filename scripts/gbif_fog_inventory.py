"""Real GBIF aggregate inventory, not a complete download or species analysis."""
import argparse,datetime,json
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

GROUPS=[("Plantae","KINGDOM"),("Fungi","KINGDOM"),("Bryophyta","PHYLUM"),
        ("Marchantiophyta","PHYLUM"),("Polypodiopsida","CLASS"),("Insecta","CLASS"),
        ("Gastropoda","CLASS"),("Amphibia","CLASS")]
BASE="https://api.gbif.org/v1/"

def run(out):
    s=requests.Session()
    s.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,
        status_forcelist=[429,500,502,503,504],allowed_methods=["GET"])))
    s.headers["User-Agent"]="kiri-research-fog-inventory/0.1"
    def get(path,params):
        r=s.get(BASE+path,params=params,timeout=60);r.raise_for_status()
        return r.json()
    rows=[]
    for name,rank in GROUPS:
        tax=get("species/match",dict(name=name,rank=rank))
        if tax.get("matchType")!="EXACT" or tax.get("rank")!=rank:
            raise ValueError("Unresolved taxonomy: "+name)
        key=tax["usageKey"]
        params=dict(taxonKey=key,country="JP",year="2019,2025",hasCoordinate="true",
            hasGeospatialIssue="false",occurrenceStatus="PRESENT",limit=0,
            facet="speciesKey",facetLimit=1000,facetMincount=100)
        q=get("occurrence/search",params)
        facet=next((f["counts"] for f in q.get("facets",[]) if f["field"].upper()=="SPECIES_KEY"
                    or f["field"].upper()=="SPECIESKEY"),None)
        if facet is None:raise ValueError("Missing species facet: "+name)
        rows.append(dict(group=name,taxon_key=key,matched_name=tax.get("scientificName"),
            params=params,record_count=q["count"],returned_species_facets=len(facet),
            potentially_truncated=len(facet)>=1000,facets=facet))
    report=dict(queried_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        status="aggregate_inventory_only",groups=rows,
        warning="Overlapping taxa; facet counts are capped raw records, not unique cells, complete richness, or eligible species. No coordinates retrieved.")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/"gbif_inventory.json").write_text(json.dumps(report,indent=2))
    print(json.dumps([{k:v for k,v in r.items() if k!="facets"} for r in rows],indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args();run(a.out)
