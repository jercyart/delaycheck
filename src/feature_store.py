# Online Feature Store на Redis + синхронизация с PostgreSQL и скрапером
import os
import json
import redis
import pandas as pd
from sqlalchemy import create_engine
from src.data.scrape_realtime import collect_all_airport_conditions

DB_URL = os.getenv("DATABASE_URL", "postgresql://aeroguard:aeroguard_pass@localhost:5432/aeroguard_db").replace("postgresql://", "postgresql+psycopg2://")
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))

class OnlineFeatureStore:
    def __init__(self, redis_host: str = REDIS_HOST, redis_port: int = REDIS_PORT):
        self.client = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)

    def materialize_from_postgres_and_web(self) -> int:
        """Материализация исторических признаков из PostgreSQL + онлайн-обогащение из METAR/новостей."""
        hist_map = {}
        try:
            engine = create_engine(DB_URL)
            df_stats = pd.read_sql("SELECT * FROM features_layer.airport_stats_store", engine)
            for _, row in df_stats.iterrows():
                hist_map[row["airport_iata"]] = {
                    "avg_delay_min": float(row["avg_delay_min"]),
                    "disruption_rate": float(row["disruption_rate"]),
                    "restriction_frequency": float(row["restriction_frequency"])
                }
        except Exception:
            pass

        live_conditions = collect_all_airport_conditions()
        count = 0
        for item in live_conditions:
            iata = item["airport_iata"]
            hist = hist_map.get(iata, {"avg_delay_min": 24.5, "disruption_rate": 0.175, "restriction_frequency": 0.05})
            feature_payload = {**item, **hist}
            self.client.set(f"airport:features:{iata}", json.dumps(feature_payload, ensure_ascii=False))
            count += 1
        return count

    def get_online_features(self, airport_iata: str) -> dict:
        """Python API для чтения онлайн-признаков аэропорта из Redis."""
        try:
            raw = self.client.get(f"airport:features:{airport_iata.upper()}")
            if raw:
                return json.loads(raw)
        except Exception:
            pass
        return {
            "airport_iata": airport_iata.upper(),
            "airport_name": airport_iata.upper(),
            "temp_c": -5.0,
            "wind_speed_ms": 4.0,
            "visibility_m": 10000,
            "precipitation_mm": 0.0,
            "metar_raw": "CACHED DEFAULT",
            "airspace_restriction_flag": 0,
            "news_snippet": "Ограничений воздушного пространства не зафиксировано",
            "avg_delay_min": 24.5,
            "disruption_rate": 0.175
        }

if __name__ == "__main__":
    store = OnlineFeatureStore()
    updated = store.materialize_from_postgres_and_web()
    print(f"В Redis материализованы онлайн-признаки для {updated} аэропортов РФ.")
    print("Пример для SVO:", store.get_online_features("SVO"))