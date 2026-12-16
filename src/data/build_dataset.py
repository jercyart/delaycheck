import os
import numpy as np
import pandas as pd

def generate_rf_flights_dataset(n_rows: int = 30000, seed: int = 42, output_path: str = "data/raw/rf_flights_raw.csv") -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    airlines = ["SU", "S7", "DP", "U6", "UT"]
    airline_weights = [0.35, 0.25, 0.18, 0.12, 0.10]

    airports = ["SVO", "DME", "VKO", "LED", "OVB", "AER", "KZN", "SVX", "MRV", "KGD"]
    origin_weights = [0.24, 0.14, 0.10, 0.14, 0.10, 0.08, 0.06, 0.06, 0.04, 0.04]

    base_distances = {
        ("OVB", "SVO"): 2810, ("SVO", "OVB"): 2810,
        ("SVO", "LED"): 635,  ("LED", "SVO"): 635,
        ("SVO", "AER"): 1360, ("AER", "SVO"): 1360,
        ("OVB", "AER"): 3360, ("AER", "OVB"): 3360,
        ("SVO", "KZN"): 720,  ("KZN", "SVO"): 720,
        ("SVO", "SVX"): 1420, ("SVX", "SVO"): 1420,
        ("SVO", "MRV"): 1350, ("MRV", "SVO"): 1350,
        ("SVO", "KGD"): 1090, ("KGD", "SVO"): 1090,
    }

    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    flight_dates = rng.choice(dates, size=n_rows)
    flight_dates_dt = pd.to_datetime(flight_dates)

    chosen_airlines = rng.choice(airlines, size=n_rows, p=airline_weights)
    origins = rng.choice(airports, size=n_rows, p=origin_weights)
    dests = []
    distances = []
    for orig in origins:
        possible_dests = [a for a in airports if a != orig]
        d = rng.choice(possible_dests)
        dests.append(d)
        dist = base_distances.get((orig, d), int(rng.integers(700, 3200)))
        distances.append(dist)

    sched_dep_hour = rng.integers(0, 24, size=n_rows)
    conn_options = np.array([45, 55, 65, 75, 90, 110, 135, 180, 240, 320])
    connection_time_min = rng.choice(
        conn_options,
        size=n_rows,
        p=[0.08, 0.10, 0.14, 0.15, 0.16, 0.12, 0.10, 0.08, 0.04, 0.03]
    )

    months = flight_dates_dt.month.values
    is_winter = np.isin(months, [12, 1, 2, 3])

    wind_speed_ms = np.round(rng.gamma(shape=2.5, scale=2.2, size=n_rows) + (is_winter * 2.0), 1)
    precipitation_mm = np.round(
        np.where(rng.random(n_rows) < 0.35, rng.exponential(scale=2.5, size=n_rows) * (1 + 0.5 * is_winter), 0.0), 1
    )
    visibility_m = np.where(
        (precipitation_mm > 3.0) | (wind_speed_ms > 12.0),
        rng.integers(500, 3500, size=n_rows),
        rng.integers(5000, 10001, size=n_rows)
    )

    high_alert_hubs = np.isin(origins, ["SVO", "DME", "VKO", "LED", "AER", "MRV", "KZN", "KGD"])
    restriction_prob = np.where(high_alert_hubs, 0.06, 0.015)
    airspace_restriction_flag = (rng.random(n_rows) < restriction_prob).astype(int)

    airline_penalty = np.select(
        [chosen_airlines == "SU", chosen_airlines == "S7", chosen_airlines == "DP", chosen_airlines == "U6", chosen_airlines == "UT"],
        [0.0, 1.5, 4.0, 9.5, 6.0]
    )
    peak_penalty = np.where(np.isin(sched_dep_hour, [6, 7, 8, 18, 19, 20, 21]), 5.5, 0.0)
    weather_penalty = (wind_speed_ms * 1.1) + (precipitation_mm * 3.8) + np.where(visibility_m < 2000, 18.0, 0.0)
    restriction_penalty = airspace_restriction_flag * rng.uniform(45, 160, size=n_rows)

    base_delay = rng.exponential(scale=8.0, size=n_rows) - 4.0
    dep_delay_min = np.round(
        np.maximum(0.0, base_delay + airline_penalty + peak_penalty + weather_penalty + restriction_penalty), 1
    )

    cancelled = np.where((dep_delay_min > 190) | ((airspace_restriction_flag == 1) & (rng.random(n_rows) < 0.25)), 1, 0)

    df = pd.DataFrame({
        "flight_id": [f"RF_{i:06d}" for i in range(1, n_rows + 1)],
        "flight_date": flight_dates_dt.strftime("%Y-%m-%d"),
        "airline": chosen_airlines,
        "origin": origins,
        "dest": dests,
        "sched_dep_hour": sched_dep_hour,
        "distance_km": distances,
        "connection_time_min": connection_time_min,
        "origin_wind_ms": wind_speed_ms,
        "origin_visibility_m": visibility_m,
        "origin_precip_mm": precipitation_mm,
        "airspace_restriction_flag": airspace_restriction_flag,
        "dep_delay_min": dep_delay_min,
        "cancelled": cancelled
    })

    dirty_idx = rng.choice(df.index, size=int(n_rows * 0.01), replace=False)
    df.loc[dirty_idx[:100], "origin_wind_ms"] = np.nan
    df.loc[dirty_idx[100:200], "connection_time_min"] = -15
    duplicates = df.sample(n=150, random_state=seed)
    df = pd.concat([df, duplicates], ignore_index=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Датасет сохранен: {output_path} ({len(df)} строк)")
    return df

if __name__ == "__main__":
    generate_rf_flights_dataset()
