from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import torch
from fmiopendata.wfs import download_stored_query


def fetch_helsinki_kumpula_hourly(
    days: int = 14, seq_len: int = 8
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Fetch hourly FMI observations for Helsinki Kumpula (FMISID 101004).

    Note: FMI WFS limits single queries to ~168 hours (7 days) per request,
    so this fetches in 7-day chunks automatically.
    """
    end_dt = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=days)

    rows: list[dict] = []
    chunk_start = start_dt

    while chunk_start < end_dt:
        chunk_end = min(chunk_start + timedelta(days=7), end_dt)
        args = [
            "fmisid=101004",
            f"starttime={chunk_start.strftime('%Y-%m-%dT%H:%M:%SZ')}",
            f"endtime={chunk_end.strftime('%Y-%m-%dT%H:%M:%SZ')}",
            "timestep=60",
            "parameters=t2m,p_sea,rh,ws_10min",
        ]
        obs = download_stored_query(
            "fmi::observations::weather::multipointcoverage", args=args
        )
        for timestamp, stations in obs.data.items():
            # Grab the first (and only) station entry for fmisid=101004
            station_data = next(iter(stations.values()))
            rows.append(
                {
                    "timestamp": timestamp,
                    "temp": station_data["Air temperature"]["value"],
                    "pressure": station_data["Pressure (msl)"]["value"],
                    "humidity": station_data["Relative humidity"]["value"],
                    "wind": station_data["Wind speed"]["value"],
                }
            )
        chunk_start = chunk_end

    if not rows:
        raise RuntimeError("No observations returned from FMI Open Data.")

    weather_df = (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .set_index("timestamp")
    )
    weather_df = weather_df.interpolate(method="linear").dropna()

    raw = weather_df.to_numpy(dtype=np.float32)
    mean = raw.mean(axis=0)
    std = np.where(raw.std(axis=0) == 0, 1.0, raw.std(axis=0))
    norm = (raw - mean) / std

    xs, ys = [], []
    for i in range(len(norm) - seq_len):
        xs.append(norm[i : i + seq_len])
        ys.append(norm[i + seq_len, 0])  # Next-hour normalized temperature

    stats = {"temp_mean": float(mean[0]), "temp_std": float(std[0])}
    return torch.tensor(np.array(xs)), torch.tensor(np.array(ys)).unsqueeze(1), stats
