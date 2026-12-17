# данные с канала план ковер (тк экспорт прямой чата на текущий момент невозможна по тех причинам)
import os
import re
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup
from datetime import datetime
from sqlalchemy import create_engine

DB_URL = os.getenv("DATABASE_URL", "postgresql://aeroguard:aeroguard_pass@localhost:5432/aeroguard_db").replace("postgresql://", "postgresql+psycopg2://")

AIRPORT_STEMS = {
    "SVO": ("шереметьев", "svo"),
    "DME": ("домодедов", "dme"),
    "VKO": ("внуков", "vko"),
    "LED": ("пулков", "петербург", "led"),
    "OVB": ("толмачев", "толмачёв", "новосибирск", "ovb"),
    "AER": ("сочи", "адлер", "aer"),
    "KZN": ("казан", "kzn"),
    "SVX": ("кольцов", "екатеринбург", "svx"),
    "MRV": ("минеральн", "минвод", "mrv"),
    "KGD": ("храбров", "калининград", "kgd"),
}

def classify_tg_post(text: str) -> tuple[int, int, str]:
    """Разметка статуса по системе эмодзи и ключевым словам канала."""
    txt_low = text.lower()
    if "🟢" in text or any(w in txt_low for w in ("сняты", "отменен", "отменён", "возобновил", "штатном режиме")):
        return 0, 0, "cleared"
    if "🔴" in text or any(w in txt_low for w in ("план «ковер»", "план «ковёр»", "режим ковер", "режим ковёр", "закрыто небо")):
        return 1, 3, "carpet_full"
    if "⛔" in text or "❌" in text or "🚫" in text or "закрыт аэропорт" in txt_low:
        return 1, 2, "airport_closed_other"
    if "🟡" in text or "🟠" in text or "по согласованию" in txt_low or "рядом с аэропортом" in txt_low:
        return 1, 1, "partial_advisory"
    return -1, -1, "ignore"

def scrape_public_tg_history(channel: str = "PlanKoverTDay", max_pages: int = 250) -> pd.DataFrame:
    """Собирает все размеченные события ограничений и их снятия из веб-архива Telegram."""
    slash = chr(47)
    base_url = f"https:{slash}{slash}t.me{slash}s{slash}{channel}"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    records = []
    before_id = None

    for _ in range(max_pages):
        url = f"{base_url}?before={before_id}" if before_id else base_url
        try:
            resp = requests.get(url, headers=headers, timeout=8)
            if resp.status_code != 200:
                break
        except Exception:
            break

        soup = BeautifulSoup(resp.text, "html.parser")
        msg_wraps = soup.select(".tgme_widget_message_wrap")
        if not msg_wraps:
            break

        min_id = None
        for wrap in msg_wraps:
            msg_div = wrap.select_one(".tgme_widget_message")
            if msg_div and msg_div.has_attr("data-post"):
                m = re.search(r"/(\d+)$", msg_div["data-post"])
                if m:
                    post_id = int(m.group(1))
                    min_id = post_id if (min_id is None or post_id < min_id) else post_id

            text_el = wrap.select_one(".tgme_widget_message_text")
            time_el = wrap.select_one("time.time")
            if not text_el or not time_el or not time_el.has_attr("datetime"):
                continue

            raw_text = text_el.get_text(" ", strip=True)
            restr_flag, severity_lvl, status_code = classify_tg_post(raw_text)
            if restr_flag == -1:
                continue

            try:
                dt = datetime.fromisoformat(time_el["datetime"])
            except Exception:
                continue

            txt_low = raw_text.lower()
            for iata, stems in AIRPORT_STEMS.items():
                if any(st in txt_low for st in stems):
                    records.append({
                        "airport_iata": iata,
                        "event_date": dt.date(),
                        "event_hour": dt.hour,
                        "day_of_week": dt.weekday(),
                        "month": dt.month,
                        "airspace_restriction_flag": restr_flag,
                        "restriction_level": severity_lvl,
                        "status_code": status_code,
                        "news_snippet": raw_text[:200],
                        "scraped_at": dt.replace(tzinfo=None)
                    })

        if not min_id or min_id == before_id:
            break
        before_id = min_id
        print(f"Обработано постов до ID {min_id}, найдено событий: {len(records)}")
        time.sleep(0.25)

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.drop_duplicates(subset=["airport_iata", "event_date", "event_hour", "status_code"])
    print(f"Собрано {len(df)} размеченных записей (вкл. 🔴, ⛔/❌, 🟡 и 🟢) с канала {channel}.")
    return df

def save_archive_to_postgres_and_csv(channel: str = "PlanKoverTDay", max_pages: int = 250):
    df = scrape_public_tg_history(channel=channel, max_pages=max_pages)
    if df.empty:
        print("Записи не найдены или канал закрыт для веб-предпросмотра.")
        return
    os.makedirs("data/raw", exist_ok=True)
    df.to_csv("data/raw/tg_carpet_history.csv", index=False)

    engine = create_engine(DB_URL)
    pg_df = pd.DataFrame({
        "airport_iata": df["airport_iata"],
        "temp_c": 0.0,
        "wind_speed_ms": 5.0,
        "visibility_m": 10000,
        "precipitation_mm": 0.0,
        "airspace_restriction_flag": df["airspace_restriction_flag"],
        "news_snippet": df["news_snippet"],
        "scraped_at": df["scraped_at"]
    })
    pg_df.to_sql("raw_weather_restrictions", engine, schema="raw_layer", if_exists="append", index=False)
    print(f"Успешно сохранено {len(pg_df)} строк в PostgreSQL и data/raw/tg_carpet_history.csv!")

if __name__ == "__main__":
    save_archive_to_postgres_and_csv("PlanKoverTDay", max_pages=250)