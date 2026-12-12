"""CLI for inverse screening and synthetic benchmark."""
import argparse
import json
from pathlib import Path
import pandas as pd
from kiri.inverse_sdm import screen_pa,screen_po,synthetic

ID = {k:str for k in ["panel_id","species_id","cell_id","region","block","split","mode"]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["PA","PO","synthetic"],required=True)
    p.add_argument("--panel")
    p.add_argument("--cells")
    p.add_argument("--occurrences")
    p.add_argument("--controls",nargs="+",default=["temperature","precipitation"])
    p.add_argument("--exposure-status",choices=["proxy","validated","synthetic"])
    p.add_argument("--independent-blocks",action="store_true",
        help="Only after documenting defensible independent validation blocks")
    p.add_argument("--out",required=True)
    a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.mode=="synthetic":
        cells,pa,occ=synthetic()
        result=pd.concat([screen_pa(pa,["temperature","precipitation"],"synthetic"),
                         screen_po(occ,cells,["temperature","precipitation"],"synthetic")],
                         ignore_index=True)
        exposure="synthetic"
    else:
        if a.exposure_status not in {"proxy","validated"}:
            p.error("real panels require explicit proxy or validated exposure status")
        exposure=a.exposure_status
        if a.mode=="PA":
            if not a.panel:p.error("--panel required")
            result=screen_pa(pd.read_csv(a.panel,dtype=ID),a.controls,exposure,a.independent_blocks)
        else:
            if not a.cells or not a.occurrences:p.error("--cells and --occurrences required")
            result=screen_po(pd.read_csv(a.occurrences,dtype=ID),
                pd.read_csv(a.cells,dtype=ID),a.controls,exposure,a.independent_blocks)
    result.to_csv(out/"species_screen.csv",index=False)
    candidate=result.get("replicated_directional_candidate",pd.Series(False,index=result.index)).eq(True)
    summary=dict(mode=a.mode,exposure_status=exposure,attempted=len(result),
        tested=int(result.status.eq("tested").sum()),directional_candidates=int(candidate.sum()),
        multiplicity_confirmed=int(result.multiplicity_confirmed.sum()),
        blocked=result.loc[result.status.eq("blocked"),"reason"].value_counts().to_dict()
        if "reason" in result else {},
        warning="Synthetic/proxy results are not biological fog evidence; PO is relative record occurrence; association is not adaptation.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(result.to_string(index=False));print(json.dumps(summary,indent=2))

if __name__=="__main__":main()
