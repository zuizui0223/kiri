"""Is GK2A 0.5 km visible imagery readable for Japan at 08:00 JST, and how is it stored?"""
import re, time, requests, h5py, fsspec, numpy as np
B = "https://noaa-gk2a-pds.s3.amazonaws.com/"
def ls(p, d="/"): t = requests.get(B, params={"list-type": 2, "prefix": p, "delimiter": d}, timeout=60).text; return re.findall(r"<Prefix>([^<]+)</Prefix>", t)[1:], re.findall(r"<Key>([^<]+)</Key><LastModified>[^<]+</LastModified>.*?<Size>(\d+)</Size>", t)  # noqa: E302, E704
for p in ("", "AMI/", "AMI/L1B/", "AMI/L1B/FD/", "AMI/L1B/LA/", "AMI/L1B/ELA/"): a, b = ls(p); print("OUT", repr(p), a[:3], a[-3:], len(a), b[:2])
for ym, d in (("202308", "20"), ("202406", "10"), ("202507", "15"), ("202610", "05"), ("202611", "20")):
    for hh in ("23", "01", "03", "06"): _, k = ls(f"AMI/L1B/FD/{ym}/{d}/{hh}/"); v = [x for x in k if "vi006" in x[0]]; print("OUT", ym, d, hh, "files", len(k), "vi006", len(v), v[:1], v[-1:])
_, k = ls("AMI/L1B/FD/202610/05/23/"); k = [x for x in k if "vi006" in x[0]][0]; t = time.time()
with fsspec.filesystem("http", block_size=2 ** 20).open(B + k[0]) as fh, h5py.File(fh) as f:
    for n, v in f.items(): print("OUT ds", n, v.shape if hasattr(v, "shape") else list(v), getattr(v, "chunks", None), getattr(v, "compression", None), getattr(v, "dtype", None))
    print("OUT attrs", {a: (f.attrs[a].tolist() if hasattr(f.attrs[a], "tolist") else f.attrs[a]) for a in f.attrs if re.search("cfac|lfac|coff|loff|longitude|radius|height|DN|Radiance|Albedo|number_of|observation_(start|end)", a)}); d = f["image_pixel_values"]; print("OUT data attrs", {a: str(d.attrs[a])[:80] for a in d.attrs}); x = d[2500:3500, 11000:14000]; print("OUT read", x.shape, x.min(), x.max(), "%.1f s" % (time.time() - t))
