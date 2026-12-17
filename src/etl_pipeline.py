# Заливка данных в 4 слоя PostgreSQL и вызов SQL-функции
import os
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text

DB_URL = os.getenv("DATABASE_URL", "postgresql://aeroguard:aeroguard_pass@localhost:5432/aeroguard_db").replace("postgresql://", "postgresql+psycopg2://")

AIRLINE_MAP = {"SU": 0, "S7": 1, "DP": 2, "U6": 3, "UT": 4}
AIRPORT_MAP = {"SVO": 0, "DME": 1, "VKO": 2, "LED": 3, "OVB": 4, "AER": 5, "KZN": 6, "SVX": 7, "MRV": 8, "KGD": 9}

def run_etl(raw_csv_path: str = "data/raw/rf_flights_raw.csv"):
    engine = create_engine(DB_URL)

    with open("sql/init_layers.sql", "r", encoding="utf-8") as f:
        sql_script = f.read()
    with engine.begin() as conn:
        conn.execute(text(sql_script))

    df_raw = pd.read_csv(raw_csv_path)
    df_raw_db = df_raw.drop_duplicates(subset=["flight_id"]).copy()
    raw_cols = [
        "flight_id", "flight_date", "airline", "origin", "dest",
        "sched_dep_hour", "distance_km", "connection_time_min", "dep_delay_min", "cancelled"
    ]
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE raw_layer.flights_raw CASCADE;"))
    df_raw_db[raw_cols].to_sql("flights_raw", engine, schema="raw_layer", if_exists="append", index=False)

    df_clean = df_raw.drop_duplicates(subset=["flight_id"]).copy()
    df_clean["origin_wind_ms"] = df_clean["origin_wind_ms"].fillna(df_clean["origin_wind_ms"].median())
    df_clean = df_clean[df_clean["connection_time_min"] > 0].copy()

    dt = pd.to_datetime(df_clean["flight_date"])
    df_clean["day_of_week"] = dt.dt.dayofweek
    df_clean["month"] = dt.dt.month
    df_clean["is_disrupted"] = np.where(
        (df_clean["cancelled"] == 1) | (df_clean["dep_delay_min"] >= df_clean["connection_time_min"] * 0.65) | (df_clean["dep_delay_min"] > 40),
        1, 0
    )

    clean_cols = [
        "flight_id", "flight_date", "day_of_week", "month", "airline", "origin", "dest",
        "sched_dep_hour", "distance_km", "connection_time_min", "dep_delay_min", "is_disrupted"
    ]
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE cleaned_layer.flights_cleaned CASCADE;"))
    df_clean[clean_cols].to_sql("flights_cleaned", engine, schema="cleaned_layer", if_exists="append", index=False)

    enriched_cols = [
        "flight_id", "flight_date", "day_of_week", "month", "airline", "origin", "dest",
        "sched_dep_hour", "distance_km", "connection_time_min",
        "origin_wind_ms", "origin_visibility_m", "origin_precip_mm", "airspace_restriction_flag", "is_disrupted"
    ]
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE enriched_layer.flights_enriched CASCADE;"))
    df_clean[enriched_cols].to_sql("flights_enriched", engine, schema="enriched_layer", if_exists="append", index=False)

    with engine.begin() as conn:
        conn.execute(text("SELECT features_layer.refresh_airport_stats();"))
    stats_df = pd.read_sql("SELECT airport_iata, disruption_rate FROM features_layer.airport_stats_store", engine)
    stats_map = dict(zip(stats_df["airport_iata"], stats_df["disruption_rate"]))

    df_feat = pd.DataFrame()
    df_feat["flight_id"] = df_clean["flight_id"]
    df_feat["airline_encoded"] = df_clean["airline"].map(AIRLINE_MAP).fillna(0).astype(int)
    df_feat["origin_encoded"] = df_clean["origin"].map(AIRPORT_MAP).fillna(0).astype(int)
    df_feat["dest_encoded"] = df_clean["dest"].map(AIRPORT_MAP).fillna(0).astype(int)
    df_feat["day_of_week"] = df_clean["day_of_week"]
    df_feat["month"] = df_clean["month"]
    df_feat["sched_dep_hour"] = df_clean["sched_dep_hour"]
    df_feat["is_night_or_morning_peak"] = df_clean["sched_dep_hour"].isin([6, 7, 8, 18, 19, 20, 21]).astype(int)
    df_feat["distance_km"] = df_clean["distance_km"]
    df_feat["connection_time_min"] = df_clean["connection_time_min"]
    df_feat["tight_connection_flag"] = (df_clean["connection_time_min"] <= 75).astype(int)
    df_feat["origin_wind_ms"] = df_clean["origin_wind_ms"]
    df_feat["origin_visibility_m"] = df_clean["origin_visibility_m"]
    df_feat["origin_precip_mm"] = df_clean["origin_precip_mm"]
    df_feat["bad_weather_index"] = np.round(
        (df_clean["origin_wind_ms"] / 15.0) + (df_clean["origin_precip_mm"] / 5.0) + (10000 - df_clean["origin_visibility_m"]) / 10000.0, 3
    )
    df_feat["airspace_restriction_flag"] = df_clean["airspace_restriction_flag"]
    df_feat["origin_hist_disruption_rate"] = df_clean["origin"].map(stats_map).fillna(0.2)
    df_feat["target_disrupted"] = df_clean["is_disrupted"]

    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE features_layer.ml_features CASCADE;"))
    df_feat.to_sql("ml_features", engine, schema="features_layer", if_exists="append", index=False)
    print(f"ETL успешно завершен: {len(df_feat)} записей загружено во все 4 слоя PostgreSQL.")

if __name__ == "__main__":
    run_etl()