"""Audit actual AHI/DEM co-registration and subpixel terrain variation.
No fog classification; spectral information is at AHI support, not DEM support.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import rasterio as rio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--terrain",required=True);p.add_argument("--ahi",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with rio.open(a.terrain) as f,rio.open(a.ahi) as g:
        if f.crs!=g.crs or f.bounds!=g.bounds:raise ValueError(f"mismatched extent or CRS: {f.bounds} {g.bounds}")
        n=int(round(g.res[0]/f.res[0]))
        if n<=0 or g.width*n!=f.width or g.height*n!=f.height:raise ValueError("not aligned nested grids")
        z=f.read(1); tpi=f.read(f.descriptions.index("tpi_500m")+1)
        b={name:g.read(i+1) for i,name in enumerate(g.descriptions)}
        for name in ("B07","B13","B15"):
            if name not in b:raise ValueError("missing thermal band "+name)
            if not 150<np.nanmedian(b[name])<350:raise ValueError("unphysical brightness temperature")
        rows=[]
        for y in range(g.height):
            for x in range(g.width):
                zz=z[y*n:(y+1)*n,x*n:(x+1)*n]
                tt=tpi[y*n:(y+1)*n,x*n:(x+1)*n]
                q=np.nanpercentile(zz,[5,50,95])
                xx,yy=g.xy(y,x)
                rows.append(dict(row=y,col=x,x_m=xx,y_m=yy,dem_coverage=float(np.isfinite(zz).mean()),
                   z_p05=q[0],z_p50=q[1],z_p95=q[2],relief_p95_p05=q[2]-q[0],
                   tpi_sd=float(np.nanstd(tt)),b13_K=b["B13"][y,x],
                   btd_104_39_K=b["B13"][y,x]-b["B07"][y,x],
                   btd_104_124_K=b["B13"][y,x]-b["B15"][y,x]))
        d=pd.DataFrame(rows);d.to_csv(out/"coarse_terrain_spectral.csv",index=False)
        report=dict(status="actual_data_fusion_audit_not_fog_detection",
            fine_grid_m=f.res[0],coarse_grid_m=g.res[0],fine_cells_per_coarse=n*n,
            coarse_pixels=len(d),valid_coarse_pixels=int(d.btd_104_39_K.notna().sum()),
            median_within_cell_relief_m=float(d.relief_p95_p05.median()),
            max_within_cell_relief_m=float(d.relief_p95_p05.max()),
            cells_relief_ge_200m=int((d.relief_p95_p05>=200).sum()),
            btd_104_39_percentiles_K=np.nanpercentile(d.btd_104_39_K,[5,50,95]).tolist(),
            note="AHI output grid is resampled; parallax not corrected; no fog label or probability")
        (out/"fusion_audit.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
        fig,ax=plt.subplots(1,3,figsize=(13,4),layout="constrained")
        relief=d.relief_p95_p05.to_numpy().reshape(g.height,g.width)
        for a0,a1,title,units in zip(ax,[z,relief,b["B13"]-b["B07"]],
             ["GSI elevation","Within-cell elevation P95–P05","AHI 10.4−3.9 μm"],
             ["m","m","K"]):
            im=a0.imshow(a1,extent=[f.bounds.left,f.bounds.right,f.bounds.bottom,f.bounds.top])
            a0.set_title(title);a0.set_xticks([]);a0.set_yticks([]);fig.colorbar(im,ax=a0,label=units,shrink=.75)
        fig.suptitle("Real-data alignment audit — not a fog map")
        fig.savefig(out/"fusion_audit.png",dpi=150);plt.close(fig)
if __name__=="__main__":main()
