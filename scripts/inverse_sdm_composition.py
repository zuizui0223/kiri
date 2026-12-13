"""Read preaggregated record counts, not V0.1 deduplicated occurrence cells."""
import argparse,pathlib
import pandas as pd
from kiri.inverse_sdm_composition import screen_counts
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--counts",required=True);p.add_argument("--cells",required=True)
    p.add_argument("--controls",nargs="+",required=True)
    p.add_argument("--exposure-status",choices=["proxy","validated"],required=True)
    p.add_argument("--out",required=True);a=p.parse_args()
    ids={k:str for k in ["panel_id","species_id","cell_id","region","block","split"]}
    r=screen_counts(pd.read_csv(a.counts,dtype=ids),pd.read_csv(a.cells,dtype=ids),
        a.controls,a.exposure_status)
    out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    r.to_csv(out/"composition_screen.csv",index=False)
    print(r.to_string(index=False))
if __name__=="__main__":main()
