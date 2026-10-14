"""
Validate CASPER 2 m temperature against ECCC station observations.

Loads a CASPER inference NetCDF (from infer_casper.py), fetches hourly ECCC
station temperatures for the same window/cities via the MSC GeoMet API,
samples CASPER at each station's nearest grid cell, aligns in UTC, and reports
skill (MAE / bias / correlation) per station and overall. Saves a CSV + figure.

Usage:
  python validate_stations.py --casper outputs/casper_aug2002.nc \
      --start 2002-08-12T00:00:00Z --end 2002-08-19T00:00:00Z \
      --cities montreal ottawa --out_prefix outputs/stations_aug2002
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eccc_obs import ECCCObs

CITY = {"montreal": (45.4972, -73.5790), "ottawa": (45.4215, -75.6972),
        "vancouver": (49.2827, -123.1207), "calgary": (51.0447, -114.0719),
        "toronto": (43.6532, -79.3832),
        # BC heat-dome (Fraser Valley) points — domain center + hard-hit towns
        "fraser_valley": (49.3970, -121.6372), "abbotsford": (49.0252, -122.3600),
        "hope": (49.3800, -121.4414), "lytton": (50.2316, -121.5824),
        # Alberta heat-dome points — Calgary domain (center ~central Alberta) + towns
        "central_alberta": (52.1786, -114.0959), "red_deer": (52.2681, -113.8112),
        "airdrie": (51.2917, -114.0144), "olds": (51.7917, -114.1069)}


def nearest_ij(lat2d, lon2d, slat, slon):
    d = (lat2d - slat) ** 2 + (lon2d - slon) ** 2
    return np.unravel_index(np.argmin(d), d.shape)


def cell_km(clat, clon, slat, slon):
    """Great-circle distance (km) station<->grid cell; used to drop out-of-domain stations."""
    import math
    dlat = math.radians(clat - slat)
    dlon = math.radians(clon - slon)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(slat)) * math.cos(math.radians(clat)) * math.sin(dlon / 2) ** 2)
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--casper", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--cities", nargs="+", default=["montreal", "ottawa"])
    ap.add_argument("--radius_km", type=float, default=40.0)
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()

    ds = xr.open_dataset(args.casper)
    lat2d, lon2d = ds["lat"].values, ds["lon"].values
    ctime = pd.to_datetime(ds["time"].values, utc=True)
    t2K = ds["T2"].values  # (time,y,x) in Kelvin

    obs = ECCCObs("https://api.weather.gc.ca")
    frames = []
    for c in args.cities:
        la, lo = CITY[c]
        df = obs.city_hourly(la, lo, args.radius_km, args.start, args.end, max_stations=8)
        if not df.empty:
            df["city"] = c
            frames.append(df)
        print(f"{c}: {0 if df.empty else df['station_id'].nunique()} stations, "
              f"{0 if df.empty else df['temp_c'].notna().sum()} temp obs")
    obs_df = pd.concat(frames, ignore_index=True)
    obs_df = obs_df.dropna(subset=["temp_c"])
    obs_df["time_utc"] = pd.to_datetime(obs_df["time_utc"], utc=True).dt.floor("h")
    # dedupe (overlapping city centers fetch the same station twice) + sort by time
    # so the time-series line plots chronologically instead of zig-zagging.
    obs_df = obs_df.drop_duplicates(subset=["station_id", "time_utc"])
    obs_df = obs_df.sort_values(["station_id", "time_utc"]).reset_index(drop=True)

    # CASPER series at each station, aligned on shared UTC hours
    ct_index = {t: k for k, t in enumerate(ctime)}
    rows = []
    for (sid, sname, city), g in obs_df.groupby(["station_id", "station_name", "city"]):
        i, j = nearest_ij(lat2d, lon2d, g["lat"].iloc[0], g["lon"].iloc[0])
        if cell_km(lat2d[i, j], lon2d[i, j], g["lat"].iloc[0], g["lon"].iloc[0]) > 3.0:
            continue  # station outside the model domain
        pred, o = [], []
        for _, r in g.iterrows():
            k = ct_index.get(r["time_utc"])
            if k is not None and np.isfinite(t2K[k, i, j]):
                pred.append(t2K[k, i, j] - 273.15)  # K -> C
                o.append(r["temp_c"])
        if len(pred) >= 5:
            pred, o = np.array(pred), np.array(o, float)
            rows.append({"station": sname, "city": city, "n": len(pred),
                         "MAE": np.mean(np.abs(pred - o)),
                         "bias": np.mean(pred - o),
                         "corr": np.corrcoef(pred, o)[0, 1],
                         "rmse": np.sqrt(np.mean((pred - o) ** 2))})
    skill = pd.DataFrame(rows).sort_values(["city", "MAE"])
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    skill.to_csv(f"{args.out_prefix}_skill.csv", index=False)
    print("\n=== CASPER vs ECCC stations (T2, deg C) ===")
    print(skill.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if len(skill):
        print(f"\nOVERALL  MAE={skill['MAE'].mean():.2f}  bias={skill['bias'].mean():+.2f}  "
              f"corr={skill['corr'].mean():.2f}  (n_stations={len(skill)})")

    # figure: scatter (all matched pairs) + one station time series
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    allp, allo = [], []
    best = None
    for (sid, sname, city), g in obs_df.groupby(["station_id", "station_name", "city"]):
        i, j = nearest_ij(lat2d, lon2d, g["lat"].iloc[0], g["lon"].iloc[0])
        if cell_km(lat2d[i, j], lon2d[i, j], g["lat"].iloc[0], g["lon"].iloc[0]) > 3.0:
            continue  # station outside the model domain
        tt, pp, oo = [], [], []
        for _, r in g.iterrows():
            k = ct_index.get(r["time_utc"])
            if k is not None and np.isfinite(t2K[k, i, j]):
                tt.append(r["time_utc"]); pp.append(t2K[k, i, j] - 273.15); oo.append(r["temp_c"])
        allp += pp; allo += oo
        if len(pp) > 10 and (best is None or len(pp) > len(best[2])):
            best = (sname, tt, pp, oo)   # fullest series = clearest representative panel
    allp, allo = np.array(allp), np.array(allo, float)
    ax[0].scatter(allo, allp, s=8, alpha=0.4)
    lim = [min(allo.min(), allp.min()) - 1, max(allo.max(), allp.max()) + 1]
    ax[0].plot(lim, lim, "k--", lw=1); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    ax[0].set_xlabel("ECCC station T2 (degC)"); ax[0].set_ylabel("CASPER T2 (degC)")
    win = f"{ctime.min():%b %d}–{ctime.max():%b %d %Y}"
    ax[0].set_title(f"{win}  (n={len(allp)})\n"
                    f"MAE={np.mean(np.abs(allp-allo)):.2f}  bias={np.mean(allp-allo):+.2f}")
    if best:
        sname, tt, pp, oo = best
        ax[1].plot(tt, oo, "k.-", label="ECCC obs", ms=4)
        ax[1].plot(tt, pp, "r.-", label="CASPER", ms=4)
        ax[1].set_title(f"Station: {sname}"); ax[1].legend(); ax[1].set_ylabel("T2 (degC)")
        fig.autofmt_xdate()
    fig.tight_layout(); fig.savefig(f"{args.out_prefix}_fig.png", dpi=130)
    print(f"\nwrote {args.out_prefix}_skill.csv and _fig.png")


if __name__ == "__main__":
    main()
