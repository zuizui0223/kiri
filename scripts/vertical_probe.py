import os
print("Access configured",[(k,os.getenv(k)) for k in ["ESA_READY","NASA_READY","JAXA_READY"]])
import requests,traceback
def get(url,**params):
    r=requests.get(url,params=params,timeout=40)
    r.raise_for_status()
    return r.json()
for query in ["*GEOPROF*","*CLDCLASS*","CAL_LID_L2_05kmCLay*"]:
    try:
        r=get("https://cmr.earthdata.nasa.gov/search/collections.json",**{"short_name":query,"options[short_name][pattern]":"true"})
        print(query,[(x["short_name"],x["id"],x.get("time_end")) for x in r["feed"]["entry"]][:25])
    except Exception: traceback.print_exc()
try:
    c=get("https://catalog.maap.eo.esa.int/catalogue/collections",limit=1000)["collections"]
    print("MAAP",len(c),[x["id"] for x in c if "EARTHCARE" in x["id"].upper() or "TC_" in x["id"]][:70])
except Exception:traceback.print_exc()
for rec in (10552039,12768877,17590866):
    try:
        z=get(f"https://zenodo.org/api/records/{rec}")
        print("ZEN",rec,z["metadata"]["title"],len(z["files"]),[(x["key"],x["size"]) for x in z["files"][:4]])
    except Exception:traceback.print_exc()
import xarray as xr
ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1",chunks=None,storage_options={"token":"anon"})
print("ERA",list(ds.data_vars))
