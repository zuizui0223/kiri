"""Contents of the day/night band files of 2023 and 2024."""
import io, sys
from pathlib import Path
import h5py, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import night as nt, night_dnb as nb
for d in ("2023-08-30", "2024-08-19", "2026-08-28"):
    for s in ("j01", "npp"):
        G = nb.keys(s, pd.Timestamp(d)); print("OUT", s, d, "granules", len(G)); g = list(G.values())[5] if len(G) > 5 else None
        if g is None: continue
        for t in g:
            with h5py.File(io.BytesIO(nt.get(f"https://{nt.B[s]}.s3.amazonaws.com/" + g[t]).content)) as f: print("OUT", s, d, g[t].split("/")[-1][:60], {k: {x: (v.shape, str(v.dtype)) for x, v in f["All_Data"][k].items()} for k in f["All_Data"]})
