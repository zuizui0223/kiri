"""Small pieces of the 5 km model archive of JMA (MSM, analyses every 3 h, 2006-) from the OPeNDAP server of RISH, Kyoto University: education and research use; one connection, one box per request."""
import io, sys, time
import numpy as np, requests
ROOT = "http://opendap.rish.kyoto-u.ac.jp/opendap/hyrax/jmadata/gpv/netcdf/"; SES = requests.Session()


def get(path, ce, tries=4):
    """Variables of a constraint expression as float arrays with scale and offset applied; None when the file is missing."""
    from scipy.io import netcdf_file
    for i in range(tries):
        try:
            r = SES.get(ROOT + path + ".nc?" + ce, timeout=120)
            if r.status_code == 404: return None
            r.raise_for_status(); f = netcdf_file(io.BytesIO(r.content), mmap=False); o = {}
            for k, v in f.variables.items():
                a = np.array(v[:]); m = np.zeros(a.shape, bool)
                for s in ("_FillValue", "missing_value"):
                    if hasattr(v, s): m |= a == getattr(v, s)
                o[k] = np.where(m, np.nan, a.astype(float) * float(getattr(v, "scale_factor", 1)) + float(getattr(v, "add_offset", 0)))
            return o
        except Exception as e: err = str(e)[:120]; time.sleep(5 * (i + 1))  # noqa: BLE001
    print("OUT FAIL", path, err); return None


def probe():
    r = SES.get(ROOT + "MSM-P/2011/0715.nc.dds", timeout=60); print("OUT", r.status_code, r.text[:1500].replace("\n", " ")); r = SES.get(ROOT + "MSM-S/2011/0715.nc.dds", timeout=60); print("OUT", r.status_code, r.text[:1500].replace("\n", " "))
    for y in (2006, 2008, 2011, 2014, 2016, 2018, 2021, 2024, 2026):
        t = time.time(); p = get(f"MSM-P/{y}/0715.nc", "rh[0:1:7][0:1:11][172:1:174][83:1:85],z[0:1:7][0:1:11][172:1:174][83:1:85],w[0:1:7][0:1:11][172:1:174][83:1:85],p[0:1:15],lat[172:1:174],lon[83:1:85],time[0:1:7]"); a = time.time() - t
        if p is None: print("OUT", y, "none"); continue
        s = get(f"MSM-S/{y}/0715.nc", "ncld_low[0:1:23][345:1:347][167:1:169],rh[0:1:23][345:1:347][167:1:169],temp[0:1:23][345:1:347][167:1:169],lat[345:1:347],lon[167:1:169]"); n = lambda v: np.round(v, 1).tolist()  # noqa: E731
        print("OUT", y, "%.1f s" % a, "lat", n(p["lat"]), "lon", n(p["lon"]), "p", n(p["p"])[:12], "time", n(p["time"])); print("OUT   rh 850", n(p["rh"][:, 5, 1, 1]), "w 850", np.round(p["w"][:, 5, 1, 1], 3).tolist(), "z 850", n(p["z"][:, 5, 1, 1]))
        if s: print("OUT   low cloud hourly", n(s["ncld_low"][:, 1, 1]), "rh", n(s["rh"][:, 1, 1])[:8], "lat", n(s["lat"]), "lon", n(s["lon"]))
        time.sleep(2)


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
