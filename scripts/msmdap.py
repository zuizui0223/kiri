"""Small pieces of the 5 km model archive of JMA (MSM, analyses every 3 h, 2006-) kept by RISH, Kyoto University, for education and research: byte ranges of the daily classic netCDF files, one connection, only the rows that are needed."""
import re, struct, sys, time
import numpy as np, requests
ROOT = "http://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/netcdf/"; SES = requests.Session(); TY = {1: ("b", 1), 2: ("c", 1), 3: ("h", 2), 4: ("i", 4), 5: ("f", 4), 6: ("d", 8)}


def fetch(url, rng, tries=5):
    for i in range(tries):
        try:
            r = SES.get(url, headers={"Range": "bytes=" + rng}, timeout=240)
            if r.status_code == 404: return None
            if r.status_code != 206: raise RuntimeError("status %d" % r.status_code)
            return r
        except Exception as e: err = str(e)[:120]; time.sleep(4 * (i + 1))  # noqa: BLE001
    print("OUT FAIL", url[-20:], err); return None


def head(path):
    """Variables of a classic netCDF file: shape, type, first byte, scale, offset."""
    r = fetch(ROOT + path, "0-16383")
    if r is None: return None
    b, p = r.content, 4; off = 8 if b[3] == 2 else 4
    def I(n=4): nonlocal p; v = int.from_bytes(b[p:p + n], "big"); p += n; return v
    def nm(): nonlocal p; n = I(); s = b[p:p + n].decode("latin1"); p += (n + 3) // 4 * 4; return s
    def at():
        nonlocal p; I(); o = {}
        for _ in range(I()):
            k, ty = nm(), I(); m = I(); c, z = TY[ty]; v = b[p:p + m * z]; p += (m * z + 3) // 4 * 4; o[k] = v if c == "c" else struct.unpack(">" + c * m, v)
        return o
    nr = I(); I(); D = [(nm(), I()) for _ in range(I())]; at(); I(); V = {}
    for _ in range(I()):
        k = nm(); d = [I() for _ in range(I())]; a = at(); ty = I(); vs = I(); bg = I(off); V[k] = dict(dims=[D[i][0] for i in d], shape=[D[i][1] or nr for i in d], rec=bool(d) and D[d[0]][1] == 0, ty=TY[ty], size=vs, begin=bg, sc=float(a.get("scale_factor", (1,))[0]), ad=float(a.get("add_offset", (0,))[0]), fill=[a[u][0] for u in ("_FillValue", "missing_value") if u in a and not isinstance(a[u], bytes)])
    return V, sum(v["size"] for v in V.values() if v["rec"])


def rows(path, V, rec, name, lead, i0, i1):
    """name[lead..., i0:i1, :] for each leading index, as physical values; many short ranges in one request."""
    v = V[name]; c, z = v["ty"]; sh = v["shape"]; nx = sh[-1]; R = []
    for q in lead:
        q = tuple(q); f = q[1:] if v["rec"] else q; s = sh[1:] if v["rec"] else sh; k = 0
        for a, n in zip((*f, i0), s[:-1]): k = k * n + a
        b = v["begin"] + (q[0] * rec if v["rec"] else 0) + k * nx * z; R.append((b, b + (i1 - i0) * nx * z - 1))
    o = np.full((len(R), i1 - i0, nx), np.nan)
    for g in range(0, len(R), 100):
        r = fetch(ROOT + path, ",".join("%d-%d" % x for x in R[g:g + 100]))
        if r is None: return None
        ct = r.headers.get("Content-Type", ""); P = {}
        if "multipart" in ct:
            for x in r.content.split(b"--" + re.search(r"boundary=\"?([^\";]+)", ct).group(1).encode())[1:-1]: h, y = x.split(b"\r\n\r\n", 1); m = re.search(rb"bytes (\d+)-(\d+)/", h, re.I); a, b = int(m.group(1)), int(m.group(2)); P[a] = y[:b - a + 1]
        else: a = int(re.search(r"bytes (\d+)-", r.headers["Content-Range"]).group(1)); P[a] = r.content
        for j, (a, b) in enumerate(R[g:g + 100], g):
            s = next(x for x in P if x <= a and x + len(P[x]) > b); d = np.frombuffer(P[s][a - s:b - s + 1], ">" + ("i" if c in "bhi" else "f") + str(z)).reshape(i1 - i0, nx); m = np.isin(d, v["fill"]) if v["fill"] else np.zeros(d.shape, bool); o[j] = np.where(m, np.nan, d.astype(float) * v["sc"] + v["ad"])
    return o


def probe():
    import glob, pandas as pd
    D = pd.concat([pd.read_pickle(sorted(glob.glob(f, recursive=True))[0])[["cam", "t0"]] for f in ("r14/**/ten.pkl", "r25/**/new.pkl", "r27/**/new.pkl")]); D["d"] = D.t0.dt.normalize(); D = D[D.t0.dt.hour.isin([9, 12, 15])]; print("OUT days in all", D.d.nunique(), str(D.d.min())[:10], str(D.d.max())[:10]); print(D.groupby([D.d.dt.year, "cam"]).d.nunique().unstack().fillna(0).astype(int).to_string())
    for p in ("MSM-P/2011/0715.nc", "MSM-S/2011/0715.nc", "MSM-S/r1h/2011/0715.nc"):
        h = head(p)
        if h is None: print("OUT none", p); continue
        for k, v in h[0].items(): print("OUT", p, k, v)
        print("OUT record", h[1])
    for y in (2012, 2018, 2026):
        t = time.time(); p, s = f"MSM-P/{y}/0715.nc", f"MSM-S/{y}/0715.nc"; H, S = head(p), head(s)
        if H is None or S is None: print("OUT", y, "missing", H is None, S is None); continue
        f = lambda n, l: rows(p, *H, n, [(a, l) for a in range(8)], 172, 174)[:, 1, 84]; g = lambda n: rows(s, *S, n, [(a,) for a in range(24)], 345, 347)[:, 1, 168]; r = lambda v, k=1: np.round(v, k).tolist()  # noqa: E731
        print("OUT", y, "P", H[0]["rh"]["shape"], "S", S[0]["rh"]["shape"], "rh 850", r(f("rh", 5)), "z", r(f("z", 5)), "w", r(f("w", 5), 3)); print("OUT  ", y, "low", r(g("ncld_low")), "rh", r(g("rh"))[:7], "T", r(g("temp"))[:4], "%.1f s" % (time.time() - t)); time.sleep(2)


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
