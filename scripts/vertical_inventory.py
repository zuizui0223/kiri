import requests,h5py,os,zipfile,fsspec,traceback,numpy as np
def get(rec):
    return requests.get(f"https://zenodo.org/api/records/{rec}",timeout=35).json()["files"]
def download(x,dest):
    r=requests.get(x["links"]["self"],stream=True,timeout=80)
    r.raise_for_status()
    with open(dest,"wb") as f:
        for b in r.iter_content(1024**2):f.write(b)
    assert os.path.getsize(dest)==x["size"]
for rec in (10552039,17590866,12768877):
    try:
        files=get(rec)
        if rec==10552039:
            print("ORBIT",sorted(x["key"][:13] for x in files)[::5])
            download(files[0],"x.h5")
            with h5py.File("x.h5") as f:
                def show(k,v):
                    if isinstance(v,h5py.Dataset):
                        print("VAR",k,v.shape,str(dict(v.attrs))[:90])
                        if k.lower().split("/")[-1] in ["lat","lon","latitude","longitude"]:print("COORD",v[...].ravel()[::2000][:36])
                f.visititems(show)
        else:
            x=files[0] if rec==17590866 else next(x for x in files if x["key"]=="radarlidar_monthly_2.5x2.5.zip")
            print("SRC",x["key"],x["links"]["self"])
            download(x,str(rec)+".zip")
            with zipfile.ZipFile(str(rec)+".zip") as z:
                print("ZIP",rec,len(z.namelist()),z.namelist()[:12])
                if rec==12768877:
                    path=next(k for k in z.namelist() if k.endswith(".nc"))
                    with h5py.File(z.extract(path)) as f:
                        for k,v in f.items():
                            print("GRID",k,v.shape,v[...].ravel()[:9])
    except Exception:traceback.print_exc()
