# FastAPI REST API + Mobile Web App интерфейс
# объединяет REST API с Pydantic-валидацией и адаптивный мобильный веб-интерфейс
import os
import time
import uuid
import joblib
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from src.feature_store import OnlineFeatureStore
from src.data.scrape_realtime import RF_AIRPORTS

app = FastAPI(
    title="DelayCheck RU — Mobile Web App & Scoring API",
    description="Система предиктивной оценки надежности стыковок авиарейсов в РФ (METAR + Росавиация + ML)",
    version="1.0.0"
)

AIRLINE_MAP = {"SU": 0, "S7": 1, "DP": 2, "U6": 3, "UT": 4}
AIRPORT_MAP = {"SVO": 0, "DME": 1, "VKO": 2, "LED": 3, "OVB": 4, "AER": 5, "KZN": 6, "SVX": 7, "MRV": 8, "KGD": 9}
MODEL_PATH = os.getenv("MODEL_PATH", "src/models/best_model.pkl")

model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
feature_store = OnlineFeatureStore()

class ConnectionCheckRequest(BaseModel):
    airline: str = Field(..., example="S7", description="Код авиакомпании (SU, S7, DP, U6, UT)")
    origin: str = Field(..., example="SVO", description="Аэропорт пересадки / вылета (IATA)")
    dest: str = Field(..., example="AER", description="Аэропорт назначения (IATA)")
    sched_dep_hour: int = Field(18, ge=0, le=23, description="Час вылета (0-23)")
    connection_time_min: int = Field(75, ge=15, le=720, description="Время на стыковку в минутах")
    distance_km: int = Field(1360, ge=100, le=10000, description="Дистанция перелета (км)")
    day_of_week: int = Field(4, ge=0, le=6)
    month: int = Field(12, ge=1, le=12)
    simulate_carpet_plan: bool = Field(False, description="Симуляция введения плана 'Ковёр' для демо")

class ConnectionCheckResponse(BaseModel):
    request_id: str
    disruption_probability: float
    is_high_risk: bool
    verdict_title: str
    recommendation: str
    weather_summary: str
    airspace_status: str
    inference_time_ms: float

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/api/v1/refresh-features")
def refresh_online_features():
    try:
        updated = feature_store.materialize_from_postgres_and_web()
        return {"status": "updated", "airports_count": updated}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/airports")
def get_airports_status():
    items = []
    for iata, info in RF_AIRPORTS.items():
        feat = feature_store.get_online_features(iata)
        items.append({"iata": iata, "name": info["name"], **feat})
    return {"airports": items}

@app.post("/api/v1/predict", response_model=ConnectionCheckResponse)
def predict_connection(req: ConnectionCheckRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="ML модель не загружена")

    t0 = time.perf_counter()
    origin_code = req.origin.upper()
    dest_code = req.dest.upper()
    airline_code = req.airline.upper()

    live = feature_store.get_online_features(origin_code)
    wind = float(live.get("wind_speed_ms", 4.0))
    visib = int(live.get("visibility_m", 10000))
    precip = float(live.get("precipitation_mm", 0.0))
    restr = 1 if req.simulate_carpet_plan else int(live.get("airspace_restriction_flag", 0))

    bad_weather_idx = round((wind / 15.0) + (precip / 5.0) + (10000 - visib) / 10000.0, 3)

    features_df = pd.DataFrame([{
        "airline_encoded": AIRLINE_MAP.get(airline_code, 1),
        "origin_encoded": AIRPORT_MAP.get(origin_code, 0),
        "dest_encoded": AIRPORT_MAP.get(dest_code, 5),
        "day_of_week": req.day_of_week,
        "month": req.month,
        "sched_dep_hour": req.sched_dep_hour,
        "is_night_or_morning_peak": 1 if req.sched_dep_hour in [6, 7, 8, 18, 19, 20, 21] else 0,
        "distance_km": req.distance_km,
        "connection_time_min": req.connection_time_min,
        "tight_connection_flag": 1 if req.connection_time_min <= 75 else 0,
        "origin_wind_ms": wind,
        "origin_visibility_m": visib,
        "origin_precip_mm": precip,
        "bad_weather_index": bad_weather_idx,
        "airspace_restriction_flag": restr
    }])

    prob = round(float(model.predict_proba(features_df)[:, 1][0]), 4)
    is_high_risk = prob >= 0.30
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    if restr == 1:
        verdict = "КРИТИЧЕСКИЙ РИСК: Ограничения неба (план «Ковёр»)"
        rec = "Высокая вероятность закрытия воздушного пространства. Рекомендуем перенести рейс или выбрать стыковку от 4 часов."
    elif is_high_risk:
        verdict = f"ВЫСОКИЙ РИСК СРЫВА ({round(prob * 100, 1)}%)"
        rec = f"Стыковка {req.connection_time_min} мин небезопасна при текущей погоде в {origin_code}. Выберите пересадку от 150 мин."
    else:
        verdict = f"НАДЁЖНАЯ СТЫКОВКА (риск {round(prob * 100, 1)}%)"
        rec = "Метеоусловия и загруженность хаба в норме. Билет можно смело оформлять."

    weather_str = f"{live.get('temp_c', 0)}°C, ветер {wind} м/с, видимость {visib} м, осадки {precip} мм"
    airspace_str = "Введены ограничения (Ковёр)" if restr == 1 else "Штатный режим работы"

    return ConnectionCheckResponse(
        request_id=str(uuid.uuid4())[:8],
        disruption_probability=prob,
        is_high_risk=is_high_risk,
        verdict_title=verdict,
        recommendation=rec,
        weather_summary=weather_str,
        airspace_status=airspace_str,
        inference_time_ms=elapsed_ms
    )

@app.get("/", response_class=HTMLResponse)
def mobile_web_app():
    html_file = Path(__file__).parent / "index.html"
    return html_file.read_text(encoding="utf-8")
