"""Stage 30 (docs/REALFOG30_PLAN.md): cloud height reported by airports and humidity from weather balloons, added to RealFog v1.1; photographs are not used. inventory | metar | sonde | test"""
import glob, io, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]; H = ("https://mesonet.agron.iastate.edu", "https://iem.weather.im"); IG = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/"  # noqa: E731
km = lambda la, lo, a, b: np.hypot((a - la) * 111.2, (b - lo) * 111.3 * np.cos(np.radians(la)))  # noqa: E731


def truth():
    """Mountain stations with visibility: fog (below 1 km, no snow), time, and the prediction of v1.1's formula with that mountain left out."""
    S = pd.concat([pd.read_pickle(G1(f"{a}/**/st.pkl")).assign(src=a) for a in ("p3s", "p5", "p6") if glob.glob(f"{a}/**/st.pkl", recursive=True)]); S["s"] = S.s.astype(str); S = S.drop_duplicates("s"); P = pd.read_pickle(G1("f6/**/any_pred.pkl")); P["s"] = P.s.astype(str); return S, P


def inventory():
    import requests
    S, P = truth(); print("OUT stations", len(S), S.src.value_counts().to_dict(), "| prediction columns", list(P.columns), len(P)); N = pd.read_pickle(G1("t5/**/new.pkl")); print("OUT t5", list(N.columns), len(N)); A = []
    for c in ("JP", "KR", "CN", "TW", "HK"):
        r = requests.get(f"{H[0]}/geojson/network/{c}__ASOS.geojson", timeout=90)
        if r.ok: A += [dict(ap=str(f["properties"].get("sid", f.get("id"))), lon=f["geometry"]["coordinates"][0], lat=f["geometry"]["coordinates"][1], elev=f["properties"].get("elevation"), c=c, beg=str(f["properties"].get("archive_begin"))[:10]) for f in r.json()["features"]]
        else: print("OUT network", c, r.status_code)
        time.sleep(1)
    A = pd.DataFrame(A).drop_duplicates("ap"); print("OUT airports", A.c.value_counts().to_dict()); r = requests.get(IG + "doc/igra2-station-list.txt", timeout=120).text; B = pd.DataFrame([dict(id=l[:11], lat=float(l[12:20]), lon=float(l[21:30]), elev=float(l[31:37]), name=l[41:71].strip(), y0=int(l[72:76]), y1=int(l[77:81]), n=int(l[82:88])) for l in r.splitlines() if l[12:20].strip() and l[21:30].strip() and l[31:37].strip() and l[82:88].strip()]); B = B[(B.y1 >= 1990) & B.lat.between(15, 50) & B.lon.between(95, 150) & (B.n > 3000)]; print("OUT sondes in the region", len(B)); o = []
    P["y"] = P["any"]; n = P.groupby("s").agg(n=("y", "size"), fog=("y", "mean"), pred=("p0", "mean"), a=("t", "min"), b=("t", "max")).reset_index().merge(S[["s", "name", "CTRY", "e", "lat", "lon", "src"]], on="s", how="left")
    for _, x in n.iterrows():
        d = km(x.lat, x.lon, A.lat.to_numpy(), A.lon.to_numpy()); q = km(x.lat, x.lon, B.lat.to_numpy(), B.lon.to_numpy()); k = d <= 120; i = np.argmin(q); o.append(dict(name=str(x["name"])[:16], c=x.CTRY, e=x.e, n=x.n, fog=100 * x.fog, pred=100 * x.pred, years=f"{str(x.a)[:4]}-{str(x.b)[:4]}", airports=int(k.sum()), nearest=round(d.min()), ids=" ".join(A.ap[np.argsort(d)[:4]]) if k.any() else "", sonde=B.name.iloc[i][:12], sonde_km=round(q[i])))
    T = pd.DataFrame(o).sort_values("fog", ascending=False); print(T.round(1).to_string(index=False)); Path("inv").mkdir(exist_ok=True); A.to_pickle("inv/ap.pkl"); B.to_pickle("inv/sonde.pkl")


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
