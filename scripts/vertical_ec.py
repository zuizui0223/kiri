import requests,h5py,os,zipfile,fsspec,traceback,numpy as np
def get(rec):
    return requests.get(f"https://zenodo.org/api/records/{rec}",timeout=35).json()["files"]
def download(x,dest):
    r=requests.get(x["links"]["self"],stream=True,timeout=80)
    r.raise_for_status()
    with open(dest,"wb") as f:
        for b in r.iter_content(1024**2):f.write(b)
    assert os.path.getsize(dest)==x["size"]

import io,pathlib
x=get(17590866)[0]
url="https://zenodo.org/records/17590866/files/"+x["key"]+"?download=1"
class Remote(io.RawIOBase):
    def __init__(self):self.i=0
    def seek(self,v,whence=0):
        self.i=([0,self.i,x["size"]][whence]+v)
        return self.i
    def tell(self):return self.i
    def seekable(self):return True
    def read(self,size=-1):
        end=x["size"] if size<0 else min(x["size"],self.i+size)
        if end<=self.i:return b""
        r=requests.get(url,headers={"Range":f"bytes={self.i}-{end-1}"},stream=True,timeout=90)
        r.raise_for_status()
        if r.status_code==200:
            raise RuntimeError("no range")
        assert r.headers["Content-Range"].startswith(f"bytes {self.i}-")
        self.i=end
        return r.content
try:z=zipfile.ZipFile(Remote())
except Exception:
    traceback.print_exc()
    download(x,"green.zip")
    z=zipfile.ZipFile("green.zip")
out=pathlib.Path("ec");out.mkdir(exist_ok=True)
names=z.namelist()
print("files",names[:20])
for i,k in enumerate(names):
    if ("AC__TC" in k or "AC_TC" in k or "ACTC" in k) and not k.endswith("/") and not "__MACOSX" in k:
        print("EXTRACT",k,z.getinfo(k).file_size)
        f=out/pathlib.Path(k).name
        f.write_bytes(z.read(k))
        if h5py.is_hdf5(f):
            with h5py.File(f) as ds:
                def show(k,v):
                    if isinstance(v,h5py.Dataset):print("EC",k,v.shape)
                ds.visititems(show)
(out/"manifest.txt").write_text("\n".join(names))
