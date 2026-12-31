"""Stage 28 B (docs/REALFOG28_PLAN.md): a small trial of WRF at 1 km over three mountains of Kyushu, driven by ERA5. days | era | names | post | test"""
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
G1 = lambda p: sorted(glob.glob(p, recursive=True))[0]  # noqa: E731
REG = {"yaku": (30.335, 130.53), "aso": (32.98, 131.17), "kiri": (31.93, 130.86)}; CAM = {"yaku": 60, "aso": 58, "kiri": 59}; ZH = np.arange(600, 2001, 50.)


def days(per=4):
    """Days with photographs of all three cameras, by month; chosen without looking at the fog."""
    import json
    D = pd.read_pickle(G1("r14/**/ten.pkl")); D = D[D.cam.isin(CAM.values()) & D.t0.dt.hour.isin([9, 12, 15]) & D.t0.dt.month.between(5, 10) & (D.t0 >= "2024-01-01")]; n = D.groupby([D.t0.dt.normalize(), "cam"]).t.nunique().unstack(); ok = n.index[(n >= 2).all(axis=1) & n.notna().all(axis=1)]; r = np.random.default_rng(1); o = []
    for m in range(5, 11): k = np.sort(ok[ok.month == m]); o += list(np.sort(r.choice(k, min(int(per), len(k)), replace=False)))
    o = [str(pd.Timestamp(v))[:10] for v in o]; print("OUT days with all three cameras", len(ok), "chosen", o); Path("days.json").write_text(json.dumps(o))


def start(day): return pd.Timestamp(day) - pd.Timedelta("12h")                                 # 21 h Japanese time of the day before = 12 UTC


def era(day, out="."):
    """ERA5 as WPS intermediate files, every 3 h from 12 UTC to 06 UTC."""
    import struct, xarray as xr
    ds = xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3", chunks=None, storage_options={"token": "anon"}); la, lo = ds.latitude.values, ds.longitude.values; i = np.flatnonzero((la >= 23) & (la <= 41)); j = np.flatnonzero((lo >= 120) & (lo <= 142)); y, x = slice(i[0], i[-1] + 1), slice(j[0], j[-1] + 1); lat0, lon0 = float(la[i[-1]]), float(lo[j[0]]); es = lambda t: 6.112 * np.exp(17.67 * (t - 273.15) / (t - 29.65)); P = ds.level.values.astype(float)  # noqa: E731
    from concurrent.futures import ThreadPoolExecutor
    for t in pd.date_range(start(day), periods=7, freq="3h"):
        q = ds.sel(time=t); V3 = ("geopotential", "temperature", "u_component_of_wind", "v_component_of_wind", "specific_humidity"); V2 = ("2m_temperature", "2m_dewpoint_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "surface_pressure", "mean_sea_level_pressure", "skin_temperature", "sea_surface_temperature", "sea_ice_cover", "land_sea_mask", "geopotential_at_surface", "snow_depth", *(f"soil_temperature_level_{k}" for k in range(1, 5)), *(f"volumetric_soil_water_layer_{k}" for k in range(1, 5)))
        with ThreadPoolExecutor(5) as ex: A = dict(zip((*V3, *V2), ex.map(lambda v: np.asarray(q[v].values[..., y, x], np.float64)[..., ::-1, :], (*V3, *V2))))
        F = []; g = 9.80665
        for k, p in enumerate(P):
            T, Q = A["temperature"][k], np.maximum(A["specific_humidity"][k], 1e-9); rh = np.clip(100 * Q * p / (.622 + .378 * Q) / es(T), 0, 100); F += [("GHT", "m", p * 100, A["geopotential"][k] / g), ("TT", "K", p * 100, T), ("UU", "m s-1", p * 100, A["u_component_of_wind"][k]), ("VV", "m s-1", p * 100, A["v_component_of_wind"][k]), ("RH", "%", p * 100, rh)]
        T, D = A["2m_temperature"], A["2m_dewpoint_temperature"]; nan = lambda v: np.where(np.isfinite(v), v, -1e30)  # noqa: E731
        F += [("TT", "K", 200100., T), ("RH", "%", 200100., np.clip(100 * es(D) / es(T), 0, 100)), ("UU", "m s-1", 200100., A["10m_u_component_of_wind"]), ("VV", "m s-1", 200100., A["10m_v_component_of_wind"]), ("PSFC", "Pa", 200100., A["surface_pressure"]), ("PMSL", "Pa", 201300., A["mean_sea_level_pressure"]), ("SKINTEMP", "K", 200100., A["skin_temperature"]), ("SST", "K", 200100., nan(A["sea_surface_temperature"])), ("SEAICE", "fraction", 200100., np.nan_to_num(A["sea_ice_cover"])), ("LANDSEA", "proprtn", 200100., A["land_sea_mask"]), ("SOILHGT", "m", 200100., A["geopotential_at_surface"] / g), ("SNOW", "kg m-2", 200100., np.maximum(A["snow_depth"], 0) * 1000)]
        for k, s in enumerate(("000007", "007028", "028100", "100289"), 1): F += [("ST" + s, "K", 200100., A[f"soil_temperature_level_{k}"]), ("SM" + s, "m3 m-3", 200100., A[f"volumetric_soil_water_layer_{k}"])]
        with open(Path(out) / f"ERA_{t:%Y-%m-%d_%H}", "wb") as f:
            w = lambda b: f.write(struct.pack(">i", len(b)) + b + struct.pack(">i", len(b)))  # noqa: E731
            for n, u, lv, a in F:
                ny, nx = a.shape; assert np.isfinite(a).all(), n
                w(struct.pack(">i", 5)); w(f"{t:%Y-%m-%d_%H:00:00}".ljust(24).encode() + struct.pack(">f", 0.) + b"ERA5 0.25 degree".ljust(32) + n.ljust(9).encode() + u.ljust(25).encode() + n.ljust(46).encode() + struct.pack(">fiii", lv, nx, ny, 0)); w(b"SWCORNER" + struct.pack(">fffff", lat0, lon0, .25, .25, 6371.229)); w(struct.pack(">i", 0)); w(a.astype(">f4").tobytes())
        print("OUT ERA5", t, len(F), "fields", a.shape, "T850 %.1f" % A["temperature"][list(P).index(850)].mean(), flush=True)


def names(reg, day, out="."):
    a, b = start(day), start(day) + pd.Timedelta("18h"); la, lo = REG[reg]; f = lambda t: f"'{t:%Y-%m-%d_%H:00:00}'"; r3 = lambda v: ", ".join([str(v)] * 3)  # noqa: E731
    Path(out, "namelist.wps").write_text(f"""&share
 wrf_core='ARW', max_dom=3, start_date={r3(f(a))}, end_date={r3(f(b))}, interval_seconds=10800, io_form_geogrid=2, nocolons=.true.,
/
&geogrid
 parent_id=1,1,2, parent_grid_ratio=1,3,3, i_parent_start=1,20,26, j_parent_start=1,20,26, e_we=61,70,61, e_sn=61,70,61,
 geog_data_res='default','default','default', dx=9000, dy=9000, map_proj='lambert', ref_lat={la}, ref_lon={lo}, truelat1=30, truelat2=34, stand_lon={lo},
 geog_data_path='/geog', opt_geogrid_tbl_path='/run/tbl'
/
&ungrib
 out_format='WPS', prefix='ERA',
/
&metgrid
 fg_name='ERA', io_form_metgrid=2, opt_metgrid_tbl_path='/run/tbl'
/
"""); d = lambda k, t: f"{k}={r3(t)},"  # noqa: E731
    Path(out, "namelist.input").write_text(f"""&time_control
 run_hours=18, {d('start_year', a.year)} {d('start_month', a.month)} {d('start_day', a.day)} {d('start_hour', a.hour)} {d('end_year', b.year)} {d('end_month', b.month)} {d('end_day', b.day)} {d('end_hour', b.hour)}
 interval_seconds=10800, input_from_file=.true.,.true.,.true., history_interval=180,30,10, history_begin_h=0,11,11, frames_per_outfile=1000,1000,1000, restart=.false., restart_interval=100000, io_form_history=2, io_form_restart=2, io_form_input=2, io_form_boundary=2, nocolons=.true.,
/
&domains
 time_step=45, max_dom=3, e_we=61,70,61, e_sn=61,70,61, e_vert=45,45,45, p_top_requested=10000, num_metgrid_levels=38, num_metgrid_soil_levels=4, dx=9000,3000,1000, dy=9000,3000,1000, grid_id=1,2,3, parent_id=0,1,2, i_parent_start=1,20,26, j_parent_start=1,20,26, parent_grid_ratio=1,3,3, parent_time_step_ratio=1,3,3, feedback=0, smooth_option=0, auto_levels_opt=2, dzbot=30., dzstretch_s=1.12, dzstretch_u=1.1, max_dz=800.,
/
&physics
 mp_physics=8,8,8, cu_physics=1,0,0, ra_lw_physics=4,4,4, ra_sw_physics=4,4,4, radt=9,9,9, bl_pbl_physics=5,5,5, sf_sfclay_physics=5,5,5, sf_surface_physics=2,2,2, bldt=0,0,0, cudt=5,5,5, icloud=1, icloud_bl=1, num_land_cat=21, num_soil_layers=4, sf_urban_physics=0,0,0, surface_input_source=1,
/
&dynamics
 hybrid_opt=2, w_damping=1, diff_opt=1,1,1, km_opt=4,4,4, diff_6th_opt=0,0,0, base_temp=290., damp_opt=3, zdamp=5000.,5000.,5000., dampcoef=0.2,0.2,0.2, khdif=0,0,0, kvdif=0,0,0, non_hydrostatic=.true.,.true.,.true., moist_adv_opt=1,1,1, scalar_adv_opt=1,1,1, gwd_opt=0, epssm=0.5,0.5,0.9,
/
&bdy_control
 spec_bdy_width=5, specified=.true.,
/
&namelist_quilt
 nio_tasks_per_group=0, nio_groups=1,
/
""")


def post(reg, day, d="."):
    """Cloud water at fixed heights above the sea (at the lowest level where the ground is higher), every 10 minutes from 8 to 15 h Japanese time."""
    import netCDF4 as nc
    Path("wo").mkdir(exist_ok=True); O = {}
    for dom in (3, 2):
        F = nc.Dataset(G1(f"{d}/wrfout_d0{dom}*")); v = F.variables; T = [bytes(x).decode().replace("_", " ") for x in v["Times"][:]]; T = pd.to_datetime([x[:11] + x[11:].replace(":", ":") if ":" in x[11:] else x for x in T], format="mixed"); z = (v["PH"][:] + v["PHB"][:]) / 9.81; z = np.asarray(.5 * (z[:, 1:] + z[:, :-1])); th = np.asarray(v["T"][:]) + 300; p = np.asarray(v["P"][:] + v["PB"][:]); tk = th * (p / 1e5) ** .2854; rho = p / 287.05 / tk; q = np.asarray(v["QCLOUD"][:]) + np.asarray(v["QICE"][:]); bl = np.asarray(v["QC_BL"][:]) if "QC_BL" in v else np.zeros_like(q); cf = np.asarray(v["CLDFRA_BL"][:]) if "CLDFRA_BL" in v else np.zeros_like(q); h = np.asarray(v["HGT"][0]); L, B, C = ((1e3 * rho * a).astype(np.float32) for a in (q, bl, cf / (1e3 * rho))); o = np.zeros((3, len(T), len(ZH), *h.shape), np.float16)
        for k, zz in enumerate(ZH):
            u = np.maximum(zz, z[:, 0]); i = np.clip((z <= u[:, None]).sum(1) - 1, 0, z.shape[1] - 2); g = lambda a, i: np.take_along_axis(a, i[:, None], 1)[:, 0]; z0, z1 = g(z, i), g(z, i + 1); w = np.clip((u - z0) / (z1 - z0), 0, 1)  # noqa: E731
            for n, a in enumerate((L, B, C)): o[n, :, k] = g(a, i) * (1 - w) + g(a, i + 1) * w
        O.update({f"q{dom}": o, f"h{dom}": h, f"la{dom}": np.asarray(v["XLAT"][0]), f"lo{dom}": np.asarray(v["XLONG"][0]), f"t{dom}": T.to_numpy(), f"t2_{dom}": np.asarray(v["T2"][:], np.float32), f"rain{dom}": np.asarray(v["RAINNC"][:], np.float32), f"z0_{dom}": z[0, 0]})
        L1 = L[:, 0] + B[:, 0]; print("OUT", reg, day, "domain", dom, "times", len(T), str(T[0]), str(T[-1]), "highest ground %.0f m" % h.max(), "lowest level %.0f m" % (z[0, 0] - h).mean(), "| cells above 600 m in cloud at the ground, by hour (UTC):", {str(t)[11:16]: round(float(100 * (L1[k][h > 600] >= .016).mean())) for k, t in enumerate(T) if t.minute == 0})
    np.savez_compressed(f"wo/{reg}_{day}.npz", **O)


def sim(dom=3):
    """Share of the slope inside cloud in the model, for each photographed band and hour."""
    import stage25 as s5
    O = []
    for f in sorted(glob.glob("wz/**/*.npz", recursive=True)):
        reg, day = Path(f).stem.split("_"); a = np.load(f); n = CAM[reg]; y, x, R = s5.centre(n); km = np.hypot((a[f"la{dom}"] - y) * 111200, (a[f"lo{dom}"] - x) * 111320 * np.cos(np.radians(y))); k = km <= max(R, 700 * (dom == 3) + 2200 * (dom == 2)); h = a[f"h{dom}"][k]; q = a[f"q{dom}"].astype(float); t = pd.DatetimeIndex(a[f"t{dom}"]) + pd.Timedelta("9h"); inc = np.maximum(q[0] >= .016, q[2] * (q[1] >= .016))[:, :, k]
        for zz in np.arange(625, 1976, 50.):
            w = np.exp(-.5 * ((h - zz) / 100) ** 2)
            if w.max() < .05: continue
            w /= w.sum(); i = int(np.argmin(abs(ZH - zz))); v = inc[:, i] @ w; rh = None
            for hr in (9, 12, 15): m = abs((t - (pd.Timestamp(day) + pd.Timedelta(hours=hr))).total_seconds()) <= 1800; O.append(dict(cam=n, h=zz, t0=pd.Timestamp(day) + pd.Timedelta(hours=hr), wrf=float(v[m].mean()), cells=int((w > .02).sum())))
    return pd.DataFrame(O)


def test():
    """S1-S4 of docs/REALFOG28_PLAN.md."""
    import realfog10 as r10, stage25 as s5
    P = pd.read_pickle(G1("r14/**/ten.pkl")); P = P[P.cam.isin(CAM.values())].drop(columns=[c for c in ("wrf", "wrf3") if c in P]); D = P.merge(sim(3), on=["cam", "h", "t0"]).merge(sim(2)[["cam", "h", "t0", "wrf"]].rename(columns=dict(wrf="wrf3")), on=["cam", "h", "t0"], how="left"); D["wrf3"] = D.wrf3.fillna(D.wrf); D.to_pickle("wo/rows.pkl") if Path("wo").mkdir(exist_ok=True) is None else None; print("OUT days", D.t0.dt.normalize().nunique(), "photographs", D.groupby("cam").t.nunique().to_dict(), "bands", {int(k): [float(g.h.min()), float(g.h.max())] for k, g in D.groupby("cam")}, "cells in a band", D.groupby("cam").cells.median().to_dict()); R = {}
    def one(d, k):
        T = r10.table(d, k); T["error"] = (abs(T.topM - T["top"]) + abs(T.midM - T["mid"])) / 2; T["rise"], T["riseM"] = T.h15 - T.h9, T.h15M - T.h9M; T["rise_error"] = abs(T.riseM - T.rise); return T
    for k in ("v11", "wrf", "wrf3"): R[k] = one(D, k); print("OUT", k, "error %.1f, afternoon %.1f, AUC %.3f" % (R[k].error.mean(), R[k].rise_error.mean(), R[k].auc.mean())); print(R[k].round(2).to_string())
    a, b = R["v11"], R["wrf"]; S = dict(S1=bool(b.error.mean() <= .8 * a.error.mean()), S2=bool(b.error["Yakushima"] <= .5 * a.error["Yakushima"]), S3=bool(b.rise_error.mean() < a.rise_error.mean()), S4=bool(b.auc.mean() >= a.auc.mean() - .03)); print("OUT", S, "go on", bool(S["S1"] + S["S2"] + S["S3"] >= 2 and S["S4"]))
    G = {k: v for k, v in D.groupby(D.t0.dt.normalize())}; K = list(G); r = np.random.default_rng(3); B = []
    for _ in range(300):
        d = pd.concat([G[K[i]] for i in r.integers(0, len(K), len(K))])
        try: x, y = one(d, "v11"), one(d, "wrf"); B.append((y.error.mean() - x.error.mean(), y.error["Yakushima"] - x.error["Yakushima"], y.rise_error.mean() - x.rise_error.mean(), y.auc.mean() - x.auc.mean()))
        except Exception: continue  # noqa: BLE001
    print("OUT difference 1 km model minus v1.1, 95 % (days drawn): error, Yakushima, afternoon, AUC", np.nanquantile(np.array(B), [.025, .5, .975], axis=0).round(2).T.tolist(), len(B)); print("OUT by hour (%)"); print((100 * D.groupby(["cam", D.t0.dt.hour])[["seen", "v11", "wrf", "wrf3"]].mean()).round(0).to_string()); print("OUT by day: share seen, v1.1, 1 km"); print((100 * D.groupby(["cam", D.t0.dt.normalize()])[["seen", "v11", "wrf"]].mean()).round(0).unstack(0).to_string())


def where():
    """After the fact: on Yakushima, is the cloud missing in the model or only in another place? Share of the ground above 900 m in cloud, 12-15 h, whole island and by side."""
    D = pd.read_pickle(G1("wt/**/rows.pkl")); D = D[(D.cam == 60) & D.t0.dt.hour.isin([12, 15])]; se = 100 * D.groupby(D.t0.dt.normalize())[["seen", "v11", "wrf"]].mean(); o = {}
    for f in sorted(glob.glob("wz/**/yaku_*.npz", recursive=True)):
        a = np.load(f); d = pd.Timestamp(Path(f).stem.split("_")[1]); h, la, lo = a["h3"], a["la3"], a["lo3"]; q = a["q3"].astype(float); t = pd.DatetimeIndex(a["t3"]) + pd.Timedelta("9h"); m = (t >= d + pd.Timedelta("11h30min")) & (t <= d + pd.Timedelta("15h")); i = np.clip(np.round((h - 600) / 50).astype(int), 0, len(ZH) - 1); y, x = np.indices(h.shape); g = np.maximum(q[0] >= .016, q[2] * (q[1] >= .016))[:, i, y, x][m]; c = np.maximum(q[0] >= .016, q[2] * (q[1] >= .016))[m]; k = h >= 900; near = (abs(la - 30.33) < .15) & (abs(lo - 130.53) < .15)
        o[d] = dict(island=100 * g[:, k].mean(), west=100 * g[:, k & (lo < 130.48)].mean(), east=100 * g[:, k & (lo > 130.56)].mean(), north=100 * g[:, k & (la > 30.38)].mean(), south=100 * g[:, k & (la < 30.29)].mean(), any_height_1100_1500=100 * c[:, 10:19][:, :, near].max(1).mean(), rain=float(np.nanmean((a["rain3"][-1] - a["rain3"][0])[k])))
    T = se.join(pd.DataFrame(o).T); print("OUT Yakushima, 12-15 h: photographs, v1.1, 1 km model at the slope; share of the ground above 900 m in cloud in the model"); print(T.round(0).to_string()); print("OUT mean", T.mean().round(1).to_dict()); w = T[(T.seen >= 25) & (T.wrf < 5)]; print("OUT days with cloud in the photographs and none at the slope in the model", len(w)); print(w.round(1).to_string())


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
