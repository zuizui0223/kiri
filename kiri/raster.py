"""Cloud-optimized GeoTIFF output contract, no inferred global product."""
from pathlib import Path
import json
import numpy as np
from .grid import tile_spec

REQUIRED={"frequency_conditional","valid_hours","scheduled_hours","coverage",
          "weather_only_share_of_resolved","lower_frequency","upper_frequency",
          "expected_contact_hours_resolved"}
def write_tile(out,west,south,arcseconds,layers,metadata,land_mask):
    import rasterio as rio
    from affine import Affine
    from rasterio.shutil import copy
    from tempfile import TemporaryDirectory
    spec=tile_spec(west,south,arcseconds);shape=(spec["height"],spec["width"])
    required_meta={"status","period","height_agl_m","vertical_datum","terrain_source",
                   "native_support","model_version","validation_scope"}
    if not required_meta<=set(metadata) or not REQUIRED<=set(layers):
        raise ValueError("missing provenance or required bands")
    mask=np.asarray(land_mask)
    if mask.shape!=shape or mask.dtype!=bool:raise ValueError("explicit land mask required")
    out=Path(out);out.mkdir(parents=True,exist_ok=True);names=list(layers)
    for k,v in layers.items():
        if np.shape(v)!=shape:raise ValueError("wrong shape for "+k)
        x=np.asarray(v,float)[mask]
        if np.any(np.isinf(x)):raise ValueError("infinite output")
        if ("frequency" in k or "share" in k or k=="coverage") and np.any(np.isfinite(x)&((x<0)|(x>1))):
            raise ValueError("invalid fraction "+k)
    dst=out/(spec["id"]+".tif")
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"tile.tif"
        with rio.open(path,"w",driver="GTiff",width=shape[1],height=shape[0],count=len(names),
                dtype="float32",crs=spec["crs"],transform=Affine(*spec["transform"]),
                nodata=np.nan,tiled=True,blockxsize=256,blockysize=256,compress="deflate") as f:
            for i,k in enumerate(names,1):
                f.write(np.where(mask,layers[k],np.nan).astype("float32"),i);f.set_band_description(i,k)
            f.update_tags(**{k:str(v) for k,v in metadata.items()},grid_spacing_arcseconds=str(arcseconds))
        copy(path,dst,driver="COG",compress="DEFLATE",blocksize=256,overview_resampling="NEAREST")
    (out/(spec["id"]+".json")).write_text(json.dumps(dict(spec=spec,metadata=metadata,bands=names),indent=2))
    return dst
