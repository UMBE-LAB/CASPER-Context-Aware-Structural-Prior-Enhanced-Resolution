"""ECCC station observations from the MSC GeoMet OGC API (climate-hourly)."""
from __future__ import annotations

import math

import pandas as pd
import requests

KMH_TO_MS = 1000.0 / 3600.0


def uv_from_met(speed_ms: float, from_deg: float) -> tuple[float, float]:
    """Met FROM bearing (deg CW from north) -> (u east, v north)."""
    b = math.radians(from_deg)
    return -speed_ms * math.sin(b), -speed_ms * math.cos(b)


def city_bbox(lat: float, lon: float, radius_km: float) -> tuple[float, float, float, float]:
    """(west, south, east, north) square of ~radius_km about a centroid."""
    dlat = radius_km / 111.0
    dlon = radius_km / (111.0 * math.cos(math.radians(lat)))
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


class ECCCObs:
    """Hourly station observations within a bbox and time window."""

    def __init__(self, base_url: str, hourly_collection: str = "climate-hourly",
                 stations_collection: str = "climate-stations", timeout_s: int = 60):
        self.base_url = base_url.rstrip("/")
        self.hourly_collection = hourly_collection
        self.stations_collection = stations_collection
        self.timeout_s = timeout_s

    def _get_all(self, collection: str, params: dict) -> list[dict]:
        """Paginated GET of an OGC-API items endpoint -> list of features."""
        url = f"{self.base_url}/collections/{collection}/items"
        feats: list[dict] = []
        offset, limit = 0, 1000
        while True:
            p = {**params, "f": "json", "limit": limit, "offset": offset}
            r = requests.get(url, params=p, timeout=self.timeout_s)
            r.raise_for_status()
            batch = r.json().get("features", [])
            feats.extend(batch)
            if len(batch) < limit:
                return feats
            offset += limit

    def hourly(self, bbox, start_utc: str, end_utc: str) -> pd.DataFrame:
        """Tidy hourly obs for a bbox over [start_utc, end_utc] (ISO Z)."""
        params = {"bbox": ",".join(f"{v:.5f}" for v in bbox),
                  "datetime": f"{start_utc}/{end_utc}"}
        rows = []
        for f in self._get_all(self.hourly_collection, params):
            p = f["properties"]
            spd_kmh, wdir_tens = p.get("WIND_SPEED"), p.get("WIND_DIRECTION")
            lon, lat = f["geometry"]["coordinates"]
            u = v = wspd = wdir = None
            if spd_kmh is not None and wdir_tens is not None:
                wspd = float(spd_kmh) * KMH_TO_MS
                wdir = float(wdir_tens) * 10.0
                u, v = uv_from_met(wspd, wdir)
            rows.append({
                "station_id": p.get("CLIMATE_IDENTIFIER"),
                "station_name": p.get("STATION_NAME"),
                "lat": float(lat), "lon": float(lon),
                "time_utc": pd.to_datetime(p.get("UTC_DATE"), utc=True),
                "temp_c": p.get("TEMP"),
                "wind_speed_ms": wspd, "wind_dir_deg": wdir, "U": u, "V": v,
            })
        df = pd.DataFrame(rows)
        return df.dropna(subset=["time_utc"]) if not df.empty else df

    def city_hourly(self, lat: float, lon: float, radius_km: float,
                    start_utc: str, end_utc: str, max_stations: int = 6) -> pd.DataFrame:
        """Hourly obs near a city centroid, keeping the best-reporting stations."""
        df = self.hourly(city_bbox(lat, lon, radius_km), start_utc, end_utc)
        if df.empty:
            return df
        df["dist_km"] = [_haversine_km(lat, lon, r.lat, r.lon)
                         for r in df.itertuples()]
        df = df[df["dist_km"] <= radius_km]
        wind_counts = (df.dropna(subset=["U"]).groupby("station_id").size()
                       .sort_values(ascending=False))
        keep = list(wind_counts.head(max_stations).index)
        return df[df["station_id"].isin(keep)].reset_index(drop=True)


if __name__ == "__main__":
    obs = ECCCObs("https://api.weather.gc.ca")
    df = obs.city_hourly(45.4972, -73.5790, 30.0,
                         "2026-06-14T00:00:00Z", "2026-06-15T00:00:00Z")
    print(f"{len(df)} rows, {df['station_id'].nunique()} stations")
    if not df.empty:
        for sid, g in df.groupby("station_id"):
            row = g.iloc[0]
            print(f"  {sid} {row['station_name']:24s} {row['dist_km']:.1f} km  "
                  f"{g['U'].notna().sum()} wind obs")
