"""List NOAA AWS Himawari L2 products and the variables in one cloud file (availability check only)."""
import re, requests, sys, io
B = "https://noaa-himawari9.s3.amazonaws.com"
def ls(prefix, delim=True):
    r = requests.get(f"{B}/?list-type=2&prefix={prefix}" + ("&delimiter=/" if delim else ""), timeout=60)
    return re.findall(r"<Prefix>([^<]+)</Prefix>", r.text)[1:], re.findall(r"<Key>([^<]+)</Key>", r.text), re.findall(r"<Size>(\d+)</Size>", r.text)
top, _, _ = ls("")
print("TOP", top)
for t in top:
    if "L2" in t:
        sub, keys, _ = ls(t)
        print("L2", t, sub[:12], keys[:3])
p, keys, sizes = ls("AHI-L2-FLDK-Clouds/2024/07/15/0300/", delim=False)
for k, s in zip(keys[:20], sizes[:20]):
    print("FILE", k, s)
if keys:
    import netCDF4
    r = requests.get(f"{B}/{keys[0]}", timeout=120)
    ds = netCDF4.Dataset("x", memory=r.content)
    for v in ds.variables:
        x = ds.variables[v]
        print("VAR", v, x.dimensions, getattr(x, "long_name", "")[:80], getattr(x, "units", ""))
