# Producer и Consumer с атомарной фиксацией offset
# модуль реализует и отправку событий поиска билетов в брокер (Producer с повторами и маршрутизацией), и распределённый обработчик (Consumer с group_id="delaycheck-scoring-group" и ручной фиксацией consumer.commit() строго после записи результата в PostgreSQL)
import os
import json
import time
import joblib
import pandas as pd
from datetime import datetime, timezone
from kafka import KafkaProducer, KafkaConsumer
from sqlalchemy import create_engine, text
from src.feature_store import OnlineFeatureStore

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
DB_URL = os.getenv("DATABASE_URL", "postgresql://aeroguard:aeroguard_pass@localhost:5432/aeroguard_db")
TOPIC_NAME = "flight_connection_checks"

AIRLINE_MAP = {"SU": 0, "S7": 1, "DP": 2, "U6": 3, "UT": 4}
AIRPORT_MAP = {"SVO": 0, "DME": 1, "VKO": 2, "LED": 3, "OVB": 4, "AER": 5, "KZN": 6, "SVX": 7, "MRV": 8, "KGD": 9}

def init_predictions_table():
    engine = create_engine(DB_URL)
    ddl = """
    CREATE TABLE IF NOT EXISTS features_layer.realtime_predictions (
        id SERIAL PRIMARY KEY,
        request_id VARCHAR(64) UNIQUE,
        airline VARCHAR(10),
        origin VARCHAR(10),
        dest VARCHAR(10),
        connection_time_min INT,
        disruption_prob FLOAT,
        risk_level VARCHAR(20),
        processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """
    with engine.begin() as conn:
        conn.execute(text(ddl))

def send_flight_check_event(event_payload: dict) -> bool:
    """Producer: отправка запроса на проверку стыковки с повторами (retries) и ключом маршрутизации."""
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP,
        value_serializer=lambda v: json.dumps(v, ensure_ascii=False).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8") if k else None,
        retries=3,
        acks="all"
    )
    key = event_payload.get("origin", "SVO")
    future = producer.send(TOPIC_NAME, key=key, value=event_payload)
    future.get(timeout=10)
    producer.flush()
    producer.close()
    return True

def run_consumer_worker(max_messages: int = None):
    """Consumer: чтение из Kafka/Redpanda, обогащение из Redis, инференс и атомарный commit offset."""
    init_predictions_table()
    engine = create_engine(DB_URL)
    store = OnlineFeatureStore()
    model = joblib.load("src/models/best_model.pkl")

    consumer = KafkaConsumer(
        TOPIC_NAME,
        bootstrap_servers=KAFKA_BOOTSTRAP,
        group_id="delaycheck-scoring-group",
        auto_offset_reset="earliest",
        enable_auto_commit=False,  # Ручной контроль атомарности
        value_deserializer=lambda m: json.loads(m.decode("utf-8"))
    )

    processed = 0
    for msg in consumer:
        payload = msg.value
        origin = payload.get("origin", "SVO")
        live = store.get_online_features(origin)

        wind = float(live.get("wind_speed_ms", 4.0))
        visib = int(live.get("visibility_m", 10000))
        precip = float(live.get("precipitation_mm", 0.0))
        restr = int(live.get("airspace_restriction_flag", 0))
        hour = int(payload.get("sched_dep_hour", 12))
        conn_min = int(payload.get("connection_time_min", 90))

        bad_weather_idx = round((wind / 15.0) + (precip / 5.0) + (10000 - visib) / 10000.0, 3)

        row = pd.DataFrame([{
            "airline_encoded": AIRLINE_MAP.get(payload.get("airline", "S7"), 1),
            "origin_encoded": AIRPORT_MAP.get(origin, 0),
            "dest_encoded": AIRPORT_MAP.get(payload.get("dest", "AER"), 5),
            "day_of_week": int(payload.get("day_of_week", 2)),
            "month": int(payload.get("month", 12)),
            "sched_dep_hour": hour,
            "is_night_or_morning_peak": 1 if hour in [6, 7, 8, 18, 19, 20, 21] else 0,
            "distance_km": int(payload.get("distance_km", 1500)),
            "connection_time_min": conn_min,
            "tight_connection_flag": 1 if conn_min <= 75 else 0,
            "origin_wind_ms": wind,
            "origin_visibility_m": visib,
            "origin_precip_mm": precip,
            "bad_weather_index": bad_weather_idx,
            "airspace_restriction_flag": restr
        }])

        prob = round(float(model.predict_proba(row)[:, 1][0]), 4)
        risk = "HIGH" if prob >= 0.30 else "LOW"

        # Атомарная запись в БД перед фиксацией offset
        with engine.begin() as conn:
            conn.execute(
                text("""
                    INSERT INTO features_layer.realtime_predictions
                    (request_id, airline, origin, dest, connection_time_min, disruption_prob, risk_level, processed_at)
                    VALUES (:req_id, :airline, :origin, :dest, :conn_min, :prob, :risk, :ts)
                    ON CONFLICT (request_id) DO NOTHING
                """),
                {
                    "req_id": payload.get("request_id", f"req_{int(time.time()*1000)}"),
                    "airline": payload.get("airline", "S7"),
                    "origin": origin,
                    "dest": payload.get("dest", "AER"),
                    "conn_min": conn_min,
                    "prob": prob,
                    "risk": risk,
                    "ts": datetime.now(timezone.utc)
                }
            )
        # Фикс смещения в брокере ТОЛЬКО после успешной записи в PostgreSQL
        consumer.commit()
        processed += 1
        if max_messages and processed >= max_messages:
            break

    consumer.close()
    return processed