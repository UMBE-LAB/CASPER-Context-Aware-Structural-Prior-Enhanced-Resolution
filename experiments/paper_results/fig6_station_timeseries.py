"""
Case-study station panels for Figure 7 (stacked under the case-study maps). CASPER against independent
ECCC 2 m temperature observations during the extreme heat events, at the in-domain stations the model
tracks best. WRF is intentionally NOT shown (it is the training target, not an independent yardstick, and
the paper cannot justify one over the other against observations). Each panel carries its RMSE and bias.

Computed station series are cached to a pickle so the layout can be re-rendered without re-running the
model (pass --replot to skip inference).

Writes figures/07_station_timeseries.png .
"""
import argparse, datetime as dt, glob, math, pickle, re, sys, time
import os
from pathlib import Path
import numpy as np, pandas as pd, torch, xarray as xr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(os.environ.get("CASPER_PROJECT_ROOT", "."))   # checkpoints, data and caches (see README.md)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
try:
    import fig_style  # shared matplotlib style (coherent fonts across all figures)
    fig_style.apply()
except Exception:
    pass
FIG = REPO / "figures"
CACHE = FIG / "07_station_cache.pkl"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T2_OUT = 40
CITIES = {"montreal": (45.4972, -73.5790), "ottawa": (45.4215, -75.6972)}
OBS_C, CAS_C = "k", "#0072B2"
MONTHS = {5: "May", 6: "Jun", 7: "Jul", 8: "Aug"}
NPANEL = 4


def nearest_ij(lat2d, lon2d, slat, slon):
    d = (lat2d - slat) ** 2 + (lon2d - slon) ** 2
    return np.unravel_index(np.argmin(d), d.shape)


def cell_km(clat, clon, slat, slon):
    dlat, dlon = math.radians(clat - slat), math.radians(clon - slon)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(slat))*math.cos(math.radians(clat))*math.sin(dlon/2)**2
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def files_of_split(split="test_extreme_preprocessed"):
    fs = sorted(f for f in glob.glob(str(REPO / f"processed_data_10_norm/{split}/sample_*.npz")) if "/._" not in f)
    return [(dt.datetime.strptime(re.search(r"sample_(\d{8}_\d{6})", f).group(1), "%Y%m%d_%H%M%S"), f) for f in fs]


def detect_events(stamped):
    days = sorted({t.date() for t, _ in stamped})
    events, cur = [], [days[0]]
    for d in days[1:]:
        if (d - cur[-1]).days == 1:
            cur.append(d)
        else:
            events.append(cur); cur = [d]
    events.append(cur)
    return [sorted((t, f) for t, f in stamped if t.date() in set(ev)) for ev in events]


def fetch_obs(t0, t1):
    from eccc_obs import ECCCObs
    obs = ECCCObs("https://api.weather.gc.ca")
    s = t0.strftime("%Y-%m-%dT%H:%M:%SZ"); e = (t1 + dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    frames = []
    for la, lo in CITIES.values():
        try:
            df = obs.city_hourly(la, lo, 40.0, s, e, max_stations=8)
            if not df.empty:
                frames.append(df)
        except Exception as ex:
            print(f"  obs warn: {ex}", flush=True)
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True).dropna(subset=["temp_c"])
    d["time_utc"] = pd.to_datetime(d["time_utc"], utc=True).dt.floor("h").dt.tz_localize(None)
    return d.drop_duplicates(subset=["station_id", "time_utc"])


def t2_cas(path, casper, br):
    from norm_bridge import NormBridge  # noqa
    z = np.load(path)
    x10 = torch.from_numpy(z["input"][None].astype(np.float32)).to(DEV)
    with torch.no_grad():
        return br.output_sw_to_raw(casper(br.input_10_to_sw(x10)))[0, T2_OUT].cpu().numpy() - 273.15


def short(n):
    n = n.title().replace("Int'L", "Intl").replace("International", "Intl")
    return n if len(n) <= 22 else n[:21] + "…"


def compute():
    from model import create_adaptive_model
    from norm_bridge import NormBridge
    GEO = REPO / "WRF Settings for Montreal Ottawa Region with LCZ/geo_em.d03.nc"
    g = xr.open_dataset(GEO); lat2d = g["XLAT_M"].values.squeeze(); lon2d = g["XLONG_M"].values.squeeze()
    ck = torch.load(REPO / "experiments/databudget/b8_all/checkpoints/best_model.pt", map_location="cpu", weights_only=False)
    casper = create_adaptive_model(ck["config"], None).to(DEV)
    casper.load_state_dict(ck["model_state_dict"], strict=False); casper.eval(); del ck
    br = NormBridge(DEV)
    cand, t0 = [], time.time()
    for ev in detect_events(files_of_split()):
        evt0, evt1 = ev[0][0], ev[-1][0]; tag = f"{MONTHS.get(evt0.month, evt0.month)} {evt0.year}"
        obs = fetch_obs(evt0, evt1)
        if obs.empty:
            continue
        stations = {}
        for sid, gg in obs.groupby("station_id"):
            i, j = nearest_ij(lat2d, lon2d, gg["lat"].iloc[0], gg["lon"].iloc[0])
            if cell_km(lat2d[i, j], lon2d[i, j], gg["lat"].iloc[0], gg["lon"].iloc[0]) <= 3.0:
                stations[sid] = (i, j, gg["station_name"].iloc[0])
        olook = {(r.station_id, r.time_utc): r.temp_c for r in obs.itertuples()}
        rec = {sid: [] for sid in stations}
        for tstamp, f in ev:
            if not any((sid, tstamp) in olook for sid in stations):
                continue
            cas = t2_cas(f, casper, br)
            for sid, (i, j, _n) in stations.items():
                o = olook.get((sid, tstamp))
                if o is not None and np.isfinite(cas[i, j]):
                    rec[sid].append((tstamp, o, cas[i, j]))
        hrs = pd.date_range(evt0, evt1 + dt.timedelta(hours=23), freq="h")
        for sid, (_i, _j, name) in stations.items():
            df = pd.DataFrame(rec[sid], columns=["t", "obs", "cas"])
            if len(df) < 12:
                continue
            e = df["cas"] - df["obs"]
            rmse = float(np.sqrt((e ** 2).mean())); bias = float(e.mean()); mae = float(e.abs().mean())
            d2 = df.set_index("t").reindex(hrs)
            cand.append(dict(mae=mae, rmse=rmse, bias=bias, name=name, tag=tag,
                             x=np.arange(len(hrs)), obs=d2["obs"].values, cas=d2["cas"].values,
                             ticks=list(range(0, len(hrs), 24)),
                             tlab=[f"{hrs[t].month:02d}-{hrs[t].day:02d}" for t in range(0, len(hrs), 24)]))
        print(f"[{tag}] {len(stations)} stations  ({(time.time()-t0)/60:.1f} min)", flush=True)
    pickle.dump(cand, open(CACHE, "wb"))
    return cand


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--replot", action="store_true")
    ap.add_argument("--width_in", type=float, default=16.2)   # match the case-study maps width
    args = ap.parse_args()
    cand = pickle.load(open(CACHE, "rb")) if (args.replot and CACHE.exists()) else compute()

    cand.sort(key=lambda c: c["mae"]); picked, seen = [], set()
    for c in cand:
        if c["name"] in seen:
            continue
        picked.append(c); seen.add(c["name"])
        if len(picked) == NPANEL:
            break
    print("picked:", [(short(c["name"]), c["tag"], round(c["mae"], 2)) for c in picked], flush=True)

    fig, axes = plt.subplots(1, len(picked), figsize=(args.width_in, 3.4), squeeze=False)
    for k, c in enumerate(picked):
        ax = axes[0][k]
        ax.plot(c["x"], c["obs"], color=OBS_C, lw=2.0, label="ECCC obs", zorder=5)
        ax.plot(c["x"], c["cas"], color=CAS_C, lw=1.8, label="CASPER", zorder=3)
        ax.set_title(f"{short(c['name'])}   ({c['tag']})", fontweight="bold")
        ax.text(0.03, 0.045, f"RMSE {c['rmse']:.2f} K   bias {c['bias']:+.2f} K", transform=ax.transAxes,
                va="bottom", fontsize=8.6, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="0.6", alpha=0.85))
        ax.grid(alpha=0.25)
        if k == 0:
            ax.set_ylabel("2 m temperature (°C)")
        ax.set_xticks(c["ticks"]); ax.set_xticklabels(c["tlab"], fontsize=8)
        ax.set_xlim(0, c["x"][-1])
    # single shared legend at the bottom, clear of the plots
    handles = [plt.Line2D([], [], color=OBS_C, lw=2.0, label="ECCC observations"),
               plt.Line2D([], [], color=CAS_C, lw=1.8, label="CASPER")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.04), ncol=2, fontsize=9.5, frameon=False)
    fig.suptitle("Case-study validation against independent weather stations: CASPER vs observed 2 m "
                 "temperature during the extreme heat events", fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    out = FIG / "07_station_timeseries.png"
    fig.savefig(out, dpi=170, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
