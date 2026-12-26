import requests,h5py,os,zipfile,fsspec,traceback,numpy as np
def get(rec):
    return requests.get(f"https://zenodo.org/api/records/{rec}",timeout=35).json()["files"]
def download(x,dest):
    r=requests.get(x["links"]["self"],stream=True,timeout=80)
    r.raise_for_status()
    with open(dest,"wb") as f:
        for b in r.iter_content(1024**2):f.write(b)
    assert os.path.getsize(dest)==x["size"]
for rec in (10552039,17590866):
    x=get(rec)[0]
    print(x["key"],x["links"]["self"])
    with fsspec.filesystem("http",block_size=262144).open(x["links"]["self"],size=x["size"]) as fh:
        if rec==10552039:
            with h5py.File(fh) as ds:
                def show(k,v):
                    if isinstance(v,h5py.Dataset):print("H5",k,v.shape,v.dtype)
                ds.visititems(show)
        else:
            with zipfile.ZipFile(fh) as z:
                print("ZIP",len(z.namelist()),z.namelist()[:10])
