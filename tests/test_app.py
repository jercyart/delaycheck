import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from api.main import app
from src.data.build_dataset import generate_rf_flights_dataset
from src.data.scrape_realtime import RF_AIRPORTS, collect_all_airport_conditions

client = TestClient(app)

def test_dataset_generator_structure():
    assert len(RF_AIRPORTS) == 10
    assert "OVB" in RF_AIRPORTS
    assert "SVO" in RF_AIRPORTS

def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True

def test_mobile_webapp_ui():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "DelayCheck" in resp.text

@patch("api.main.feature_store.get_online_features")
def test_predict_safe_connection(mock_features):
    mock_features.return_value = {
        "temp_c": 15.0,
        "wind_speed_ms": 2.0,
        "visibility_m": 10000,
        "precipitation_mm": 0.0,
        "airspace_restriction_flag": 0
    }
    payload = {
        "airline": "SU",
        "origin": "OVB",
        "dest": "AER",
        "sched_dep_hour": 12,
        "connection_time_min": 240,
        "distance_km": 3360,
        "day_of_week": 2,
        "month": 7,
        "simulate_carpet_plan": False
    }
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_high_risk"] is False
    assert body["inference_time_ms"] < 500

@patch("api.main.feature_store.get_online_features")
def test_predict_carpet_plan_high_risk(mock_features):
    mock_features.return_value = {
        "temp_c": -10.0,
        "wind_speed_ms": 14.0,
        "visibility_m": 1200,
        "precipitation_mm": 4.0,
        "airspace_restriction_flag": 0
    }
    payload = {
        "airline": "U6",
        "origin": "SVO",
        "dest": "AER",
        "sched_dep_hour": 19,
        "connection_time_min": 55,
        "distance_km": 1360,
        "day_of_week": 4,
        "month": 12,
        "simulate_carpet_plan": True
    }
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_high_risk"] is True
    assert "КРИТИЧЕСКИЙ РИСК" in body["verdict_title"]
    assert "Ковёр" in body["airspace_status"]

@patch("src.data.scrape_realtime.fetch_metar_weather")
@patch("src.data.scrape_realtime.scrape_airspace_restrictions")
def test_scraper_pipeline(mock_news, mock_metar):
    mock_metar.return_value = {
        "temp_c": -5.0, "wind_speed_ms": 5.0, "visibility_m": 8000, "precipitation_mm": 0.0, "metar_raw": "TEST"
    }
    mock_news.return_value = ["в аэропорту шереметьево введен план ковёр и временные ограничения"]
    res = collect_all_airport_conditions()
    svo = next(x for x in res if x["airport_iata"] == "SVO")
    assert svo["airspace_restriction_flag"] == 1

@patch("src.feature_store.collect_all_airport_conditions")
def test_feature_store_fallback(mock_collect):
    from src.feature_store import OnlineFeatureStore
    store = OnlineFeatureStore(redis_host="nonexistent_host_test")
    fallback = store.get_online_features("SVO")
    assert fallback["airport_iata"] == "SVO"

def test_etl_mappings():
    from src.etl_pipeline import AIRLINE_MAP, AIRPORT_MAP
    assert AIRLINE_MAP["SU"] == 0
    assert AIRPORT_MAP["OVB"] == 4

@patch("src.etl_pipeline.pd.DataFrame.to_sql")
@patch("src.etl_pipeline.pd.read_sql")
@patch("src.etl_pipeline.create_engine")
def test_etl_pipeline_execution(mock_engine, mock_read_sql, mock_to_sql, tmp_path):
    import pandas as pd
    from src.etl_pipeline import run_etl
    mock_read_sql.return_value = pd.DataFrame([{"airport_iata": "SVO", "disruption_rate": 0.18}])
    sample_csv = tmp_path / "sample.csv"
    df = pd.DataFrame([
        {
            "flight_id": "RF_000001", "flight_date": "2025-12-10", "airline": "SU",
            "origin": "SVO", "dest": "AER", "sched_dep_hour": 18, "distance_km": 1360,
            "connection_time_min": 75, "origin_wind_ms": 6.0, "origin_visibility_m": 8000,
            "origin_precip_mm": 0.0, "airspace_restriction_flag": 0, "dep_delay_min": 12.0, "cancelled": 0
        }
    ])
    df.to_csv(sample_csv, index=False)
    run_etl(str(sample_csv))
    assert mock_to_sql.called

@patch("src.feature_store.collect_all_airport_conditions")
def test_feature_store_materialize_mock(mock_collect):
    from unittest.mock import MagicMock
    from src.feature_store import OnlineFeatureStore
    mock_collect.return_value = [
        {"airport_iata": "OVB", "airport_name": "Толмачёво", "temp_c": -17.0, "wind_speed_ms": 4.0, "visibility_m": 10000, "precipitation_mm": 0.0, "airspace_restriction_flag": 0}
    ]
    store = OnlineFeatureStore()
    store.client = MagicMock()
    count = store.materialize_from_postgres_and_web()
    assert count == 1
    
def test_dataset_generator_isolated(tmp_path):
    temp_file = tmp_path / "isolated_flights.csv"
    df = generate_rf_flights_dataset(n_rows=200, seed=7, output_path=str(temp_file))
    assert temp_file.exists()
    assert len(df) == 350

def test_radar_alerts_and_flight_board_endpoints():
    resp_radar = client.get("/api/v1/radar/OVB")
    assert resp_radar.status_code == 200
    assert "weekly" in resp_radar.json()

    resp_alerts = client.get("/api/v1/alerts")
    assert resp_alerts.status_code == 200
    assert len(resp_alerts.json()["live_alerts"]) == 4

    resp_flight = client.get("/api/v1/flight-status/S72501")
    assert resp_flight.status_code == 200
    assert resp_flight.json()["hub"] == "OVB"

    resp_stats = client.get("/api/v1/hub-carpet-stats")
    assert resp_stats.status_code == 200
    assert "hubs" in resp_stats.json()

@patch("src.data.scrape_realtime.requests.get")
def test_scrape_airspace_restrictions_html(mock_get):
    from unittest.mock import MagicMock
    from src.data.scrape_realtime import scrape_airspace_restrictions

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.text = '<div class="tgme_widget_message_text">🔴 В аэропорту Шереметьево введен план Ковёр</div>'
    mock_get.return_value = mock_resp

    posts = scrape_airspace_restrictions()
    assert len(posts) >= 1
    assert "Шереметьево" in posts[0]

@patch("src.data.scrape_tg_archive.pd.DataFrame.to_sql")
@patch("src.data.scrape_tg_archive.pd.DataFrame.to_csv")
@patch("src.data.scrape_tg_archive.create_engine")
@patch("src.data.scrape_tg_archive.requests.get")
def test_tg_archive_scraper_full(mock_get, mock_engine, mock_to_csv, mock_to_sql):
    from unittest.mock import MagicMock
    from src.data.scrape_tg_archive import classify_tg_post, save_archive_to_postgres_and_csv

    # 1. Проверяем все ветки классификации эмодзи
    assert classify_tg_post("🟢 Ограничения в Шереметьево сняты") == (0, 0, "cleared")
    assert classify_tg_post("🔴 Введен план «Ковёр» во Внуково") == (1, 3, "carpet_full")
    assert classify_tg_post("⛔ Закрыт аэропорт Казань") == (1, 2, "airport_closed_other")
    assert classify_tg_post("🟡 Прием по согласованию в Пулково") == (1, 1, "partial_advisory")
    assert classify_tg_post("Обычная новость без статуса") == (-1, -1, "ignore")

    # 2. Проверяем парсинг HTML и сохранение в БД/CSV (с моками, без записи на диск)
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.text = """
    <div class="tgme_widget_message_wrap">
        <div class="tgme_widget_message" data-post="PlanKoverTDay/105">
            <div class="tgme_widget_message_text">🔴 В аэропорту Шереметьево введен план «Ковёр»</div>
            <time class="time" datetime="2026-12-16T04:15:00+00:00"></time>
        </div>
    </div>
    """
    mock_get.return_value = mock_resp

    save_archive_to_postgres_and_csv(channel="PlanKoverTDay", max_pages=1)
    assert mock_to_csv.called
    assert mock_to_sql.called

