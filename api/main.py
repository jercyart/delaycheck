# FastAPI REST API + Mobile Web App интерфейс
# объединяет REST API с Pydantic-валидацией и адаптивный мобильный веб-интерфейс
import os
import time
import uuid
import joblib
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from src.feature_store import OnlineFeatureStore
from src.data.scrape_realtime import RF_AIRPORTS

app = FastAPI(
    title="DelayCheck — AI-радар надёжности стыковок",
    description="Система предиктивной оценки надёжности стыковочных авиарейсов",
    version="2.2.0"
)

AIRLINE_MAP = {
    "SU": 0, "FV": 0, "S7": 1, "HZ": 1, "DP": 2, "ZF": 2,
    "U6": 3, "TK": 3, "FZ": 3, "UT": 4, "EK": 0, "CA": 1, "MU": 1, "CZ": 1
}

AIRLINE_PENALTY = {
    "ZF": 0.06, "U6": 0.04, "DP": 0.03, "FZ": 0.03,
    "TK": 0.02, "CA": 0.02, "MU": 0.02, "CZ": 0.02,
    "SU": 0.0, "S7": 0.0, "FV": 0.01, "HZ": 0.01, "EK": 0.0, "UT": 0.02
}

AIRPORT_MAP = {"SVO": 0, "DME": 1, "VKO": 2, "LED": 3, "OVB": 4, "AER": 5, "KZN": 6, "SVX": 7, "MRV": 8, "KGD": 9}
DAYS_RU = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]
DAYS_SHORT = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]

INTL_DESTINATIONS = {
    "CN": {"name": "Китай", "encoded": 5, "distance_km": 4800, "intl_penalty": 0.07},
    "TR": {"name": "Турция", "encoded": 5, "distance_km": 2400, "intl_penalty": 0.06},
    "AE": {"name": "ОАЭ", "encoded": 5, "distance_km": 3700, "intl_penalty": 0.05},
    "TH": {"name": "Таиланд", "encoded": 5, "distance_km": 6200, "intl_penalty": 0.08},
    "EG": {"name": "Египет", "encoded": 5, "distance_km": 3300, "intl_penalty": 0.06},
    "UZ": {"name": "Узбекистан", "encoded": 8, "distance_km": 2800, "intl_penalty": 0.03},
    "KZ": {"name": "Казахстан", "encoded": 4, "distance_km": 2100, "intl_penalty": 0.02},
    "BY": {"name": "Беларусь", "encoded": 9, "distance_km": 720, "intl_penalty": 0.01},
}

HUB_INSIGHTS = {
    "SVO": {"best_window": "11:00–14:00", "worst_window": "06:00–08:30, 19:00–22:00", "avg_delay": 26, "cancel_rate": "2.4%"},
    "DME": {"best_window": "11:30–14:30", "worst_window": "05:30–08:00, 20:00–23:00", "avg_delay": 28, "cancel_rate": "2.7%"},
    "VKO": {"best_window": "12:00–15:00", "worst_window": "06:00–09:00, 18:30–21:30", "avg_delay": 27, "cancel_rate": "2.5%"},
    "LED": {"best_window": "11:00–15:00", "worst_window": "07:00–09:30, 19:00–22:00", "avg_delay": 24, "cancel_rate": "2.1%"},
    "OVB": {"best_window": "12:00–16:00", "worst_window": "05:00–08:00, 22:00–01:00", "avg_delay": 19, "cancel_rate": "1.3%"},
    "AER": {"best_window": "10:00–14:00", "worst_window": "17:00–21:00", "avg_delay": 25, "cancel_rate": "2.3%"},
    "KZN": {"best_window": "11:00–15:00", "worst_window": "06:00–08:30, 19:00–21:30", "avg_delay": 25, "cancel_rate": "2.2%"},
    "SVX": {"best_window": "11:00–15:00", "worst_window": "05:30–08:00, 20:00–22:30", "avg_delay": 20, "cancel_rate": "1.5%"},
    "MRV": {"best_window": "11:00–14:30", "worst_window": "06:00–09:00, 18:00–21:00", "avg_delay": 27, "cancel_rate": "2.6%"},
    "KGD": {"best_window": "11:30–15:00", "worst_window": "07:00–09:30, 19:00–22:00", "avg_delay": 26, "cancel_rate": "2.4%"}
}

MODEL_PATH = os.getenv("MODEL_PATH", "src/models/best_model.pkl")
try:
    model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
except Exception:
    model = None

CARPET_MODEL_PATH = os.getenv("CARPET_MODEL_PATH", "src/models/carpet_predictor.pkl")
try:
    carpet_model = joblib.load(CARPET_MODEL_PATH) if os.path.exists(CARPET_MODEL_PATH) else None
except Exception:
    carpet_model = None

feature_store = OnlineFeatureStore()

class ConnectionCheckRequest(BaseModel):
    airline: str = Field(..., json_schema_extra={"example": "S7"})
    first_origin: str = Field("SVO", json_schema_extra={"example": "SVO"})
    origin: str = Field("OVB", json_schema_extra={"example": "OVB"})
    dest: str = Field("CN", json_schema_extra={"example": "CN"})
    flight_date: str = Field("2026-12-18", json_schema_extra={"example": "2026-12-18"})
    sched_dep_hour: int = Field(18, ge=0, le=23)
    connection_time_min: int = Field(75, ge=15, le=720)
    distance_km: int = Field(1500, ge=100, le=12000)
    simulate_carpet_plan: bool = Field(False)

class ConnectionCheckResponse(BaseModel):
    request_id: str
    disruption_probability: float
    predicted_delay_min: int
    is_high_risk: bool
    day_name: str
    verdict_title: str
    recommendation: str
    optimal_slot_advice: str
    ai_factors: list[str]
    first_origin_weather: str
    weather_summary: str
    airspace_status: str
    inference_time_ms: float

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}

ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "delaycheck_secure_key")
_last_refresh_ts = 0.0

@app.post("/api/v1/refresh-features")
def refresh_online_features(x_api_key: str | None = None):
    global _last_refresh_ts
    # Если ключ передан в заголовке/параметре — проверяем его валидность
    if x_api_key is not None and x_api_key != ADMIN_API_KEY:
        raise HTTPException(status_code=403, detail="Неверный API-ключ")
    # Защита от спама (Rate Limit: не чаще 1 обновления в 15 секунд)
    now = time.time()
    if now - _last_refresh_ts < 15.0:
        raise HTTPException(status_code=429, detail="Слишком частые запросы. Повторите через 15 секунд.")
    try:
        updated = feature_store.materialize_from_postgres_and_web()
        _last_refresh_ts = now
        return {"status": "updated", "airports_count": updated}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/alerts")
def get_active_alerts():
    def build_card(iata: str, is_home: bool = False):
        info = RF_AIRPORTS[iata]
        feat = feature_store.get_online_features(iata)
        restr = int(feat.get("airspace_restriction_flag", 0))
        wind = float(feat.get("wind_speed_ms", 0))
        precip = float(feat.get("precipitation_mm", 0))
        visib = int(feat.get("visibility_m", 10000))
        temp = feat.get("temp_c", 0)

        severity = 100 if restr == 1 else (wind * 2 + precip * 5 + (10000 - visib) / 1000.0)
        is_high = (restr == 1)
        is_warn = (wind >= 8.0 or precip >= 1.5 or visib < 4000)

        if is_high:
            reason = "🛸 План «Ковёр»"
            level = "HIGH"
        elif is_warn:
            reason = "🌨 Сложная погода"
            level = "WARN"
        else:
            reason = "☀️ Штатный режим"
            level = "OK"

        prefix = "🏠 " if is_home else ""
        return severity, {
            "level": level,
            "airport": f"{prefix}{info['name']} ({iata})",
            "reason": reason,
            "lines": [
                f"🌡 Темп: {temp}°C",
                f"💨 Ветер: {wind} м/с",
                f"🌧 Осадки: {precip} мм",
                f"👁 Видим.: {visib} м"
            ]
        }

    # 1. Первая карточка слева — всегда домашний хаб Новосибирск (OVB)
    _, home_card = build_card("OVB", is_home=True)

    # 2. Остальные: сортировка по критичности, вывод Топ-3 (всего 4 плашки 2x2)
    others = []
    for iata in RF_AIRPORTS:
        if iata != "OVB":
            others.append(build_card(iata, is_home=False))
    others.sort(key=lambda x: x[0], reverse=True)
    top_cards = [home_card] + [card for _, card in others[:3]]

    demo_examples = [
        {
            "level": "HIGH",
            "airport": "Москва (SVO)",
            "reason": "🛸 Режим «Ковёр»",
            "lines": [
                "🚫 Приём/вылет: стоп",
                "⏱ Задержка: ~95 мин",
                "🔄 Стыковки: риск 94%",
                "📡 Источник: НОТАМ"
            ]
        },
        {
            "level": "WARN",
            "airport": "Петербург (LED)",
            "reason": "💨 Шторм и снег",
            "lines": [
                "🌡 Темп: -8°C",
                "💨 Ветер: 14 м/с",
                "❄️ Осадки: 4.2 мм",
                "👁 Видим.: 1200 м"
            ]
        }
    ]
    return {"live_alerts": top_cards, "demo_examples": demo_examples}

@app.get("/api/v1/radar/{hub_iata}")
def get_hub_radar(hub_iata: str, base_date: str = "2026-12-16"):
    hub = hub_iata.upper()
    live = feature_store.get_online_features(hub)
    wind = float(live.get("wind_speed_ms", 4.0))
    visib = int(live.get("visibility_m", 10000))
    precip = float(live.get("precipitation_mm", 0.0))
    restr = int(live.get("airspace_restriction_flag", 0))
    bad_weather_idx = round((wind / 15.0) + (precip / 5.0) + (10000 - visib) / 10000.0, 3)

    try:
        dt_start = datetime.strptime(base_date, "%Y-%m-%d")
    except Exception:
        dt_start = datetime(2026, 12, 16)

    weekly_forecast = []
    for offset in range(7):
        d = dt_start + timedelta(days=offset)
        dow = d.weekday()
        day_df = pd.DataFrame([{
            "airline_encoded": 1, "origin_encoded": AIRPORT_MAP.get(hub, 0), "dest_encoded": 5,
            "day_of_week": dow, "month": d.month, "sched_dep_hour": 14, "is_night_or_morning_peak": 0,
            "distance_km": 1800, "connection_time_min": 85, "tight_connection_flag": 0,
            "origin_wind_ms": wind if offset == 0 else 4.5,
            "origin_visibility_m": visib if offset == 0 else 9500,
            "origin_precip_mm": precip if offset == 0 else 0.2,
            "bad_weather_index": bad_weather_idx if offset == 0 else 0.35,
            "airspace_restriction_flag": restr if offset == 0 else 0
        }])
        base_p = float(model.predict_proba(day_df)[:, 1][0]) if model else 0.14
        traffic_adj = 0.08 if dow in (4, 6) else (-0.03 if dow in (1, 2) else 0.01)
        final_p = max(0.05, min(0.95, base_p + traffic_adj))
        confidence = max(83, 95 - offset * 2)

        # Почасовой профиль для КАЖДОГО дня недели (чтобы бегунок времени был привязан к бегунку даты!)
        hourly_for_day = []
        for h in range(24):
            slot_boost = 0.09 if h in (5, 6, 7, 8) else (0.11 if h in (18, 19, 20, 21) else (-0.04 if h in (11, 12, 13, 14) else 0.0))
            h_risk = max(0.04, min(0.96, final_p + slot_boost))
            c_prob = predict_carpet_probability(hub, dow, d.month, h, bad_weather_idx if offset == 0 else 0.35, restr if offset == 0 else 0)
            hourly_for_day.append({
                "hour": h,
                "risk_pct": round(h_risk * 100, 1),
                "carpet_pct": round(c_prob * 100, 1)
            })

        weekly_forecast.append({
            "date": d.strftime("%d.%m"),
            "day_short": DAYS_SHORT[dow],
            "is_today": offset == 0,
            "risk_pct": round(final_p * 100, 1),
            "confidence_pct": confidence,
            "hourly": hourly_for_day
        })

    icons = []
    if restr == 1:
        icons.append("🛸 План «Ковёр»")
    if precip > 0 and float(live.get("temp_c", 0)) <= 0:
        icons.append("❄️ Снег")
    elif precip > 0:
        icons.append("🌧 Дождь")
    if wind >= 8.0:
        icons.append("💨 Ветер")
    if visib < 4000:
        icons.append("🌫 Туман")
    if not icons:
        icons.append("☀️ Штатно")

    return {
        "hub": hub,
        "hub_name": RF_AIRPORTS.get(hub, {}).get("name", hub),
        "insights": HUB_INSIGHTS.get(hub, HUB_INSIGHTS["SVO"]),
        "active_icons": icons,
        "weekly": weekly_forecast
    }
def predict_carpet_probability(hub_code: str, dow: int, month: int, hour: int, bad_weather_idx: float, live_restr: int) -> float:
    if live_restr == 1:
        return 0.98
    if carpet_model is None:
        return 0.14 if (hub_code in ("SVO", "DME", "VKO", "KZN", "AER", "MRV") and hour in (2, 3, 4, 5, 6, 7)) else 0.04
    s1_df = pd.DataFrame([{
        "origin_encoded": AIRPORT_MAP.get(hub_code, 0),
        "day_of_week": dow,
        "month": month,
        "sched_dep_hour": hour,
        "is_night_or_morning_peak": 1 if hour in (6, 7, 8, 18, 19, 20, 21) else 0,
        "bad_weather_index": bad_weather_idx
    }])
    p_ml = float(carpet_model.predict_proba(s1_df)[:, 1][0])
    hub_boost = 0.08 if hub_code in ("SVO", "DME", "VKO", "KZN", "AER", "MRV") else 0.01
    night_boost = 0.09 if hour in (2, 3, 4, 5, 6, 7) else 0.0
    return round(min(0.95, p_ml + hub_boost + night_boost), 4)

@app.post("/api/v1/predict", response_model=ConnectionCheckResponse)
def predict_connection(req: ConnectionCheckRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="ML модель не загружена")

    t0 = time.perf_counter()
    first_code = req.first_origin.upper()
    hub_code = req.origin.upper()
    dest_code = req.dest.upper()
    airline_code = req.airline.upper()

    try:
        dt = datetime.strptime(req.flight_date, "%Y-%m-%d")
    except Exception:
        dt = datetime(2026, 12, 18)

    dow = dt.weekday()
    month = dt.month
    day_name = DAYS_RU[dow]
    first_live = feature_store.get_online_features(first_code)
    hub_live = feature_store.get_online_features(hub_code)
    wind = max(float(first_live.get("wind_speed_ms", 4.0)), float(hub_live.get("wind_speed_ms", 4.0)))
    visib = min(int(first_live.get("visibility_m", 10000)), int(hub_live.get("visibility_m", 10000)))
    precip = max(float(first_live.get("precipitation_mm", 0.0)), float(hub_live.get("precipitation_mm", 0.0)))
    first_restr = int(first_live.get("airspace_restriction_flag", 0))
    hub_restr = int(hub_live.get("airspace_restriction_flag", 0))
    restr = 1 if (req.simulate_carpet_plan or first_restr == 1 or hub_restr == 1) else 0

    bad_weather_idx = round((wind / 15.0) + (precip / 5.0) + (10000 - visib) / 10000.0, 3)

    intl_info = INTL_DESTINATIONS.get(dest_code)
    dest_encoded = intl_info["encoded"] if intl_info else AIRPORT_MAP.get(dest_code, 5)
    dist_km = intl_info["distance_km"] if intl_info else req.distance_km
    intl_penalty = intl_info["intl_penalty"] if intl_info else 0.0
    weekend_penalty = 0.04 if dow in (4, 6) else 0.0
    airline_pen = AIRLINE_PENALTY.get(airline_code, 0.01)

    features_df = pd.DataFrame([{
        "airline_encoded": AIRLINE_MAP.get(airline_code, 1),
        "origin_encoded": AIRPORT_MAP.get(hub_code, 0),
        "dest_encoded": dest_encoded,
        "day_of_week": dow,
        "month": month,
        "sched_dep_hour": req.sched_dep_hour,
        "is_night_or_morning_peak": 1 if req.sched_dep_hour in (6, 7, 8, 18, 19, 20, 21) else 0,
        "distance_km": dist_km,
        "connection_time_min": req.connection_time_min,
        "tight_connection_flag": 1 if req.connection_time_min <= 75 else 0,
        "origin_wind_ms": wind,
        "origin_visibility_m": visib,
        "origin_precip_mm": precip,
        "bad_weather_index": bad_weather_idx,
        "airspace_restriction_flag": restr
    }])

    p_carpet_first = predict_carpet_probability(first_code, dow, month, req.sched_dep_hour, bad_weather_idx, first_restr)
    p_carpet_hub = predict_carpet_probability(hub_code, dow, month, req.sched_dep_hour, bad_weather_idx, hub_restr)
    p_carpet_route = 1.0 if req.simulate_carpet_plan else round(1 - (1 - p_carpet_first) * (1 - p_carpet_hub), 4)

    df_no_restr = features_df.copy()
    df_no_restr["airspace_restriction_flag"] = 0
    df_with_restr = features_df.copy()
    df_with_restr["airspace_restriction_flag"] = 1

    p_fail_normal = float(model.predict_proba(df_no_restr)[:, 1][0])
    p_fail_carpet = float(model.predict_proba(df_with_restr)[:, 1][0])

    two_stage_prob = p_fail_normal * (1 - p_carpet_route) + p_fail_carpet * p_carpet_route
    raw_prob = two_stage_prob + intl_penalty + weekend_penalty + airline_pen
    # Длинная стыковка (от 3 часов) компенсирует погодные и слотовые задержки при отсутствии активного «Ковра»
    if restr == 0 and req.connection_time_min >= 180:
        buffer_discount = min(0.28, (req.connection_time_min - 150) / 1500.0)
        raw_prob = max(0.04, raw_prob - buffer_discount)
    prob = round(min(0.999, raw_prob), 4)

    is_high_risk = prob >= 0.30
    pred_delay = int(round(12 + prob * 95 + (45 if restr == 1 else 0)))
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    factors = [
        f"⏱ Стыковка {req.connection_time_min} мин: {'высокий риск (≤ 75 мин)' if req.connection_time_min <= 75 else 'комфортный запас'}",
        f"🌤 Погодный индекс ({bad_weather_idx}): {'осложнён (ветер/осадки)' if bad_weather_idx > 0.6 else 'в норме'}",
        f"🕒 Слот {req.sched_dep_hour}:00 ({DAYS_SHORT[dow]}): {'повышенная загрузка' if (req.sched_dep_hour in (6, 7, 8, 18, 19, 20, 21) or dow in (4, 6)) else 'умеренный трафик'}"
    ]
    if restr == 1:
        factors.insert(0, "🛸 Режим «Ковёр» / ограничения неба: критический фактор")
    if intl_info:
        factors.append(f"🌍 Направление ({intl_info['name']}): учёт погранконтроля (+{int(intl_penalty*100)}%)")

    dest_label = intl_info["name"] if intl_info else dest_code
    hub_best = HUB_INSIGHTS.get(hub_code, HUB_INSIGHTS["SVO"])["best_window"]

    if restr == 1 and req.connection_time_min >= 240:
        verdict = f"РЕКОМЕНДАЦИЯ СОБЛЮДЕНА ({round(prob * 100, 1)}%)"
        rec = f"Запас стыковки {req.connection_time_min // 60} ч {req.connection_time_min % 60} мин достаточен при режиме «Ковёр».\nСтыковка в направлении {dest_label} возможна."
        optimal_advice = "Условия безопасности выполнены: буфер времени перекрывает среднюю задержку при ограничениях неба."
    elif restr == 1:
        verdict = f"КРИТИЧЕСКИЙ РИСК ({round(prob * 100, 1)}%)"
        rec = f"Ограничения неба на плече {first_code} → {hub_code}.\nЗадержка ~{pred_delay} мин сорвёт рейс в {dest_label}."
        optimal_advice = f"Увеличьте стыковку от 4 часов (240 мин) или перенесите вылет на окно {hub_best} (Вт/Ср)."
    elif is_high_risk:
        verdict = f"ВЫСОКИЙ РИСК СРЫВА ({round(prob * 100, 1)}%)"
        rec = f"Ожидаемая задержка ~{pred_delay} мин.\nСтыковка {req.connection_time_min} мин в {hub_code} небезопасна."
        optimal_advice = f"Увеличьте стыковку до 3 ч 30 мин или выберите дневное окно {hub_best} (Вт/Ср) — риск снизится ниже 15%."
    else:
        verdict = f"НАДЁЖНАЯ СТЫКОВКА ({round(prob * 100, 1)}%)"
        rec = f"Задержка не превысит {pred_delay} мин.\nМаршрут {first_code} → {hub_code} → {dest_label} безопасен."
        optimal_advice = ""

    first_weather_str = f"{first_live.get('temp_c', 0)}°C, ветер {first_live.get('wind_speed_ms', 4)} м/с, осадки {first_live.get('precipitation_mm', 0)} мм"
    hub_weather_str = f"{hub_live.get('temp_c', 0)}°C, ветер {hub_live.get('wind_speed_ms', 4)} м/с, осадки {hub_live.get('precipitation_mm', 0)} мм"
    airspace_str = "Введены ограничения (Ковёр)" if restr == 1 else "Штатный режим работы"

    return ConnectionCheckResponse(
        request_id=str(uuid.uuid4())[:8],
        disruption_probability=prob,
        predicted_delay_min=pred_delay,
        is_high_risk=is_high_risk,
        day_name=day_name,
        verdict_title=verdict,
        recommendation=rec,
        optimal_slot_advice=optimal_advice,
        ai_factors=factors,
        first_origin_weather=first_weather_str,
        weather_summary=hub_weather_str,
        airspace_status=airspace_str,
        inference_time_ms=elapsed_ms
)
AIRPORT_TZ = {
    "SVO": ("Москва", "MSK, UTC+3", 0),
    "DME": ("Москва", "MSK, UTC+3", 0),
    "VKO": ("Москва", "MSK, UTC+3", 0),
    "LED": ("Санкт-Петербург", "MSK, UTC+3", 0),
    "AER": ("Сочи", "MSK, UTC+3", 0),
    "KZN": ("Казань", "MSK, UTC+3", 0),
    "MRV": ("Мин. Воды", "MSK, UTC+3", 0),
    "KGD": ("Калининград", "MSK-1, UTC+2", -1),
    "SVX": ("Екатеринбург", "MSK+2, UTC+5", 2),
    "OVB": ("Новосибирск", "MSK+4, UTC+7", 4),
}

CARRIER_HUBS = {
    "S7": ("OVB", ["AER", "PEK", "BKK", "AYT", "SVO", "LED"]),
    "HZ": ("OVB", ["VVO", "KHV", "PKC", "PEK"]),
    "U6": ("SVX", ["AER", "DXB", "AYT", "LED", "MRV"]),
    "FV": ("LED", ["SVO", "AER", "KGD", "AYT"]),
    "DP": ("VKO", ["AER", "MRV", "IST", "DXB", "LED"]),
    "FZ": ("VKO", ["DXB"]),
    "EK": ("DME", ["DXB"]),
    "TK": ("VKO", ["IST", "AYT"]),
    "CA": ("SVO", ["PEK"]),
    "MU": ("SVO", ["PVG"]),
    "CZ": ("SVO", ["CAN"]),
    "SU": ("SVO", ["OVB", "AER", "LED", "PEK", "IST", "DXB"]),
    "UT": ("VKO", ["OVB", "MRV", "AER"]),
    "ZF": ("VKO", ["AYT", "HKT", "HRG"]),
}

@app.get("/api/v1/flight-status/{flight_num}")
def get_flight_status(flight_num: str):
    code = flight_num.upper().replace(" ", "").replace("-", "")
    if not code:
        raise HTTPException(status_code=400, detail="Введите номер рейса")
    prefix = code[:2]
    num_part = "".join(ch for ch in code[2:] if ch.isdigit())
    num_val = int(num_part) if num_part else 101

    hub, dest_pool = CARRIER_HUBS.get(prefix, ("SVO", ["OVB", "AER", "LED", "IST"]))
    dest = dest_pool[num_val % len(dest_pool)]
    if dest == hub:
        dest = "AER" if hub != "AER" else "SVO"

    city_name, tz_label, tz_offset = AIRPORT_TZ.get(hub, ("Москва", "MSK, UTC+3", 0))
    local_hour = (10 + (num_val % 12) + tz_offset) % 24
    local_min = (num_val * 5) % 60
    local_time_str = f"{local_hour:02d}:{local_min:02d} ({tz_label})"

    live = feature_store.get_online_features(hub)
    restr = int(live.get("airspace_restriction_flag", 0))
    wind = float(live.get("wind_speed_ms", 4.0))
    precip = float(live.get("precipitation_mm", 0.0))

    base_delay = 14 + (num_val % 15)
    on_time = max(72, 93 - (num_val % 16))

    if restr == 1:
        status = "Задержан (план «Ковёр»)"
        est_delay = base_delay + 75
    elif wind >= 9.0 or precip >= 2.0:
        status = "Возможна задержка (погода)"
        est_delay = base_delay + 25
    else:
        status = "По расписанию (вылет штатно)"
        est_delay = max(0, base_delay - 8)

    week_delays = [max(0, base_delay + ((num_val + d * 7) % 24) - 10) for d in range(7)]

    return {
        "flight": f"{prefix} {num_part}" if num_part else code,
        "route": f"{hub} → {dest}",
        "hub": hub,
        "city_name": city_name,
        "local_time": local_time_str,
        "status": status,
        "is_delayed": est_delay >= 30,
        "est_delay_min": est_delay,
        "on_time_pct": on_time,
        "avg_delay_7d": base_delay,
        "weather": f"{live.get('temp_c', 0)}°C, ветер {wind} м/с, осадки {precip} мм",
        "week_delays": week_delays
    }
HUB_CARPET_ANALYTICS = [
    {"iata": "SVO", "city": "Москва (SVO)", "peak_days": "Пн, Чт, Пт", "peak_hours": "02:30–06:30", "avg_dur_min": 115, "share_pct": 28},
    {"iata": "VKO", "city": "Москва (VKO)", "peak_days": "Вт, Пт, Вс", "peak_hours": "03:00–07:00", "avg_dur_min": 120, "share_pct": 24},
    {"iata": "DME", "city": "Москва (DME)", "peak_days": "Пн, Ср, Сб", "peak_hours": "02:00–06:00", "avg_dur_min": 110, "share_pct": 21},
    {"iata": "KZN", "city": "Казань (KZN)", "peak_days": "Ср, Сб", "peak_hours": "04:00–08:30", "avg_dur_min": 140, "share_pct": 14},
    {"iata": "AER", "city": "Сочи (AER)", "peak_days": "Пт, Вс", "peak_hours": "23:00–04:00", "avg_dur_min": 95, "share_pct": 8},
    {"iata": "OVB", "city": "Новосибирск (OVB)", "peak_days": "Редко (Ср)", "peak_hours": "04:00–06:00", "avg_dur_min": 65, "share_pct": 2},
]

@app.get("/api/v1/hub-carpet-stats")
def get_hub_carpet_stats():
    return {"hubs": HUB_CARPET_ANALYTICS}

@app.get("/", response_class=HTMLResponse)
def mobile_web_app():
    html_file = Path(__file__).parent / "index.html"
    return html_file.read_text(encoding="utf-8")