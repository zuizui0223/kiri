"""Hash-pinned public raster cache. No source, raster or threshold fallback."""
import argparse,hashlib,pathlib,shutil,time,zipfile
import requests

SOURCES={
    "elev.zip":("https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_5m_elev.zip",
        "c52cdf0e838909876ef0082c6b955a985e70accf13315f813519d0a68f380cca",
        ["wc2.1_5m_elev.tif"]),
    "worldclim.zip":("https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_5m_bio.zip",
        "8099ed250162d4698b7dcbb1b85dd0c2a83e5db555ac76f626940cd4db2c2268",
        [f"wc2.1_5m_bio_{k}.tif" for k in (1,12,15,17)])}
CAP=1024*1024*1024

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def acquire(root,name):
    url,want,_=SOURCES[name]
    root=pathlib.Path(root);root.mkdir(parents=True,exist_ok=True)
    target=root/name
    if target.is_file() and digest(target)==want:
        print("RASTER_CACHE_HIT",name,want,flush=True);return target
    if target.exists():target.unlink()
    part=target.with_suffix(".part")
    errors=[]
    for i in range(4):
        part.unlink(missing_ok=True)
        try:
            h=hashlib.sha256();n=0
            with requests.get(url,stream=True,timeout=(60,120),
                    headers={"User-Agent":"kiri-noncommercial-academic-research/0.28"}) as r:
                r.raise_for_status()
                with part.open("wb") as f:
                    for b in r.iter_content(1024*1024):
                        n+=len(b)
                        if n>CAP:raise ValueError("raster download size cap")
                        h.update(b);f.write(b)
            if h.hexdigest()!=want:raise ValueError("raster SHA256 mismatch")
            part.replace(target)
            print("RASTER_ACQUIRED",name,n,want,flush=True);return target
        except (requests.RequestException,OSError,ValueError) as e:
            part.unlink(missing_ok=True)
            errors.append(str(e)[:250])
            print("RASTER_RETRY",name,i+1,errors[-1],flush=True)
            if i<3:time.sleep(2**i*5)
    raise RuntimeError(f"pinned raster unavailable: {name}: {errors}")

def prepare(root):
    return {name:acquire(root,name) for name in SOURCES}

def extract(root,dest):
    for name,(_,want,members) in SOURCES.items():
        p=pathlib.Path(root)/name
        if not p.is_file() or digest(p)!=want:raise ValueError("missing or changed cached raster: "+name)
        with zipfile.ZipFile(p) as z:
            for member in members:
                paths=[x for x in z.namelist() if pathlib.PurePosixPath(x).name==member]
                if len(paths)!=1:raise ValueError("archive member: "+member)
                with z.open(paths[0]) as src,(pathlib.Path(dest)/member).open("wb") as dst:
                    shutil.copyfileobj(src,dst,1024*1024)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--cache",required=True);a=p.parse_args()
    prepare(a.cache)
