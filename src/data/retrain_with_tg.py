import os
import joblib
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score

AIRPORT_MAP = {"SVO": 0, "DME": 1, "VKO": 2, "LED": 3, "OVB": 4, "AER": 5, "KZN": 6, "SVX": 7, "MRV": 8, "KGD": 9}
AIRLINE_MAP = {"SU": 0, "S7": 1, "DP": 2, "U6": 3, "UT": 4}

def build_enriched_dataset_and_retrain():
    flights_path = "data/processed/rf_flights_cleaned.csv"
    tg_path = "data/raw/tg_carpet_history.csv"

    df = pd.read_csv(flights_path)
    dt = pd.to_datetime(df["flight_date"])
    df["day_of_week"] = dt.dt.day_of_week
    df["month"] = dt.dt.month

    engine = create_engine(os.getenv("DATABASE_URL", "postgresql://aeroguard:aeroguard_pass@postgres:5432/aeroguard_db").replace("postgresql://", "postgresql+psycopg2://"))
    tg = pd.read_sql(
        "SELECT DISTINCT airport_iata, EXTRACT(DOW FROM scraped_at)::int AS day_of_week, "
        "EXTRACT(HOUR FROM scraped_at)::int AS event_hour, airspace_restriction_flag, "
        "airspace_restriction_flag * 2 AS restriction_level "
        "FROM raw_layer.raw_weather_restrictions",
        engine
    )
    if not tg.empty:
        print(f"Загружено {len(tg)} уникальных событий из PostgreSQL (история Telegram + METAR).")

        tg_agg = tg.groupby(["airport_iata", "day_of_week", "event_hour"], as_index=False).agg(
            tg_flag=("airspace_restriction_flag", "max"),
            tg_severity=("restriction_level", "max")
        )
        df = df.merge(
            tg_agg,
            left_on=["origin", "day_of_week", "sched_dep_hour"],
            right_on=["airport_iata", "day_of_week", "event_hour"],
            how="left"
        )
        df["airspace_restriction_flag"] = np.where(
            df["tg_flag"].notna(),
            df["tg_flag"].fillna(0).astype(int),
            df["airspace_restriction_flag"],
        )
        sev = df["tg_severity"].fillna(0)

        target_col = "is_disrupted" if "is_disrupted" in df.columns else ("disrupted" if "disrupted" in df.columns else None)
        if target_col is None:
            df["is_disrupted"] = ((df["dep_delay_min"] > df["connection_time_min"] - 15) | (df["cancelled"] == 1)).astype(int)
            target_col = "is_disrupted"

        df.loc[sev == 3, target_col] = np.where(df.loc[sev == 3, "connection_time_min"] < 180, 1, df.loc[sev == 3, target_col])
        df.loc[sev == 2, target_col] = np.where(df.loc[sev == 2, "connection_time_min"] < 150, 1, df.loc[sev == 2, target_col])
        df.loc[sev == 1, target_col] = np.where(df.loc[sev == 1, "connection_time_min"] < 90, 1, df.loc[sev == 1, target_col])
        df.drop(columns=["airport_iata", "event_hour", "tg_flag", "tg_severity"], inplace=True, errors="ignore")
    else:
        print("Архив tg_carpet_history.csv не найден, обучение на базовом датасете.")
        target_col = "is_disrupted" if "is_disrupted" in df.columns else "disrupted"
        if target_col not in df.columns:
            df["is_disrupted"] = ((df["dep_delay_min"] > df["connection_time_min"] - 15) | (df["cancelled"] == 1)).astype(int)
            target_col = "is_disrupted"

    df = df.drop_duplicates().dropna(subset=["origin", "dest", "airline", "connection_time_min"])
    df["airline_encoded"] = df["airline"].map(AIRLINE_MAP).fillna(1).astype(int)
    df["origin_encoded"] = df["origin"].map(AIRPORT_MAP).fillna(0).astype(int)
    df["dest_encoded"] = df["dest"].map(AIRPORT_MAP).fillna(5).astype(int)
    df["is_night_or_morning_peak"] = df["sched_dep_hour"].isin([6, 7, 8, 18, 19, 20, 21]).astype(int)
    df["tight_connection_flag"] = (df["connection_time_min"] <= 75).astype(int)
    df["bad_weather_index"] = (
        (df["origin_wind_ms"] / 15.0)
        + (df["origin_precip_mm"] / 5.0)
        + (10000 - df["origin_visibility_m"]) / 10000.0
    ).round(3)

    os.makedirs("src/models", exist_ok=True)

    # 1. Переобучение Stage 1 (carpet_predictor.pkl)
    s1_features = ["origin_encoded", "day_of_week", "month", "sched_dep_hour", "is_night_or_morning_peak", "bad_weather_index"]
    X1_tr, X1_te, y1_tr, y1_te = train_test_split(df[s1_features], df["airspace_restriction_flag"], test_size=0.2, random_state=42, stratify=df["airspace_restriction_flag"])
    s1_model = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.05, random_state=42)
    s1_model.fit(X1_tr, y1_tr)
    s1_auc = roc_auc_score(y1_te, s1_model.predict_proba(X1_te)[:, 1])
    joblib.dump(s1_model, "src/models/carpet_predictor.pkl")
    print(f"[Stage 1] carpet_predictor.pkl обновлён! Новый ROC-AUC = {s1_auc:.4f}")

    # 2. Переобучение Stage 2 (best_model.pkl)
    s2_features = [
        "airline_encoded", "origin_encoded", "dest_encoded", "day_of_week", "month",
        "sched_dep_hour", "is_night_or_morning_peak", "distance_km", "connection_time_min",
        "tight_connection_flag", "origin_wind_ms", "origin_visibility_m", "origin_precip_mm",
        "bad_weather_index", "airspace_restriction_flag"
    ]
    X2_tr, X2_te, y2_tr, y2_te = train_test_split(df[s2_features], df[target_col], test_size=0.2, random_state=42, stratify=df[target_col])
    s2_model = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42)
    s2_model.fit(X2_tr, y2_tr)

    probs = s2_model.predict_proba(X2_te)[:, 1]
    preds_03 = (probs >= 0.30).astype(int)
    print(f"[Stage 2] best_model.pkl обновлён! ROC-AUC = {roc_auc_score(y2_te, probs):.4f} | Recall@0.30 = {recall_score(y2_te, preds_03):.4f} | Precision@0.30 = {precision_score(y2_te, preds_03):.4f}")
    joblib.dump(s2_model, "src/models/best_model.pkl")

if __name__ == "__main__":
    build_enriched_dataset_and_retrain()
