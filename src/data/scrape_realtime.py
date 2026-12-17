import json
import requests
from bs4 import BeautifulSoup
from datetime import datetime, timezone
from src.data.scrape_tg_archive import AIRPORT_STEMS

RF_AIRPORTS = {
    "SVO": {"icao": "UUEE", "name": "Шереметьево", "city": "Москв", "lat": 55.9726, "lon": 37.4146},
    "DME": {"icao": "UUDD", "name": "Домодедово", "city": "Москв", "lat": 55.4088, "lon": 37.9063},
    "VKO": {"icao": "UUWW", "name": "Внуково", "city": "Москв", "lat": 55.5915, "lon": 37.2615},
    "LED": {"icao": "ULLI", "name": "Пулково", "city": "Петербург", "lat": 59.8003, "lon": 30.2625},
    "OVB": {"icao": "UNNT", "name": "Толмачёво", "city": "Новосибирск", "lat": 55.0126, "lon": 82.6507},
    "AER": {"icao": "URSS", "name": "Сочи", "city": "Сочи", "lat": 43.4499, "lon": 39.9566},
    "KZN": {"icao": "UWKD", "name": "Казань", "city": "Казан", "lat": 55.6062, "lon": 49.2787},
    "SVX": {"icao": "USSS", "name": "Кольцово", "city": "Екатеринбург", "lat": 56.7431, "lon": 60.8027},
    "MRV": {"icao": "URMM", "name": "Минеральные Воды", "city": "Минеральн", "lat": 44.2251, "lon": 43.0819},
    "KGD": {"icao": "UMKK", "name": "Храброво", "city": "Калининград", "lat": 54.8900, "lon": 20.5926},
}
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
def fetch_metar_weather(icao: str) -> dict | None:
    base = "https://aviationweather.gov"
    url = base + "/api/data/metar"
    try:
        resp = requests.get(url, params={"ids": icao, "format": "json"}, timeout=8)
        if resp.status_code == 200 and resp.json():
            data = resp.json()[0]
            wspd_kt = data.get("wspd", 0) or 0
            wind_ms = round(float(wspd_kt) * 0.5144, 1)
            visib_raw = str(data.get("visib", "10+"))
            visibility_m = 10000 if "+" in visib_raw else int(float(visib_raw) * 1609)
            temp_c = float(data.get("temp", 0.0) or 0.0)
            raw_ob = data.get("rawOb", "")
            precip_mm = 2.5 if any(code in raw_ob for code in ["SN", "RA", "FZ", "GR", "TS"]) else 0.0
            return {
                "temp_c": temp_c,
                "wind_speed_ms": wind_ms,
                "visibility_m": min(visibility_m, 10000),
                "precipitation_mm": precip_mm,
                "metar_raw": raw_ob
            }
    except Exception:
        pass
    return None

def fetch_open_meteo_fallback(lat: float, lon: float) -> dict:
    base = "https://open-meteo.com"
    url = base + "/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,precipitation,wind_speed_10m,visibility",
        "wind_speed_unit": "ms"
    }
    try:
        resp = requests.get(url, params=params, timeout=8).json()
        curr = resp.get("current", {})
        return {
            "temp_c": curr.get("temperature_2m", 0.0),
            "wind_speed_ms": curr.get("wind_speed_10m", 3.0),
            "visibility_m": int(curr.get("visibility", 10000)),
            "precipitation_mm": curr.get("precipitation", 0.0),
            "metar_raw": "OPEN-METEO LIVE"
        }
    except Exception:
        return {"temp_c": 0.0, "wind_speed_ms": 4.0, "visibility_m": 10000, "precipitation_mm": 0.0, "metar_raw": "DEFAULT"}

def scrape_airspace_restrictions() -> list[str]:
    # Парсинг публичных Telegram-каналов и новостных лент об ограничениях неба (план «Ковёр»)
    # Укажи короткие имена публичных каналов (то, что идёт после t.me/ в профиле канала)
    tg_channels = [
        "korenyako",          # Официальный канал представителя Росавиации (Артём Кореняко)
        "favt_ru",            # Официальный канал Росавиации
        "PlanKoverTDay",      # «План Ковер сегодня»
    ]
    slash = chr(47)
    sources = [f"https:{slash}{slash}t.me{slash}s{slash}{ch}" for ch in tg_channels] + [f"https:{slash}{slash}www.rbc.ru{slash}short_news"]

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    collected_posts = []

    for url in sources:
        try:
            resp = requests.get(url, headers=headers, timeout=5)
            if resp.status_code != 200:
                continue
            soup = BeautifulSoup(resp.text, "html.parser")
            tg_msgs = soup.select(".tgme_widget_message_text")
            if tg_msgs:
                for msg in tg_msgs[-10:]:
                    txt = msg.get_text(" ", strip=True)
                    if txt:
                        collected_posts.append(txt)
            else:
                for tag in soup.find_all(["a", "span", "h3"]):
                    txt = tag.get_text(" ", strip=True)
                    if 20 <= len(txt) <= 220:
                        collected_posts.append(txt)
        except Exception:
            continue

    return collected_posts


def collect_all_airport_conditions() -> list:
    headlines = scrape_airspace_restrictions()
    aviation_words = ("аэропорт", "рейс", "авиа", "небо", "воздушн", "росавиац", "прием и выпуск", "приём и выпуск")
    restriction_words = ("ковер", "ковёр", "ограничения на прием", "ограничения на приём", "закрыто небо", "план «ковер»", "план «ковёр»")
    cancel_words = ("сняты", "отменен", "отменён", "возобновил", "штатном режиме")
    results = []

    for iata, info in RF_AIRPORTS.items():
        weather = fetch_metar_weather(info["icao"])
        if not weather:
            weather = fetch_open_meteo_fallback(info["lat"], info["lon"])

        restriction_flag = 0
        matched_snippet = "Ограничений воздушного пространства не зафиксировано"
        for text in headlines:
            txt_low = text.lower()
            has_city = any(st in txt_low for st in AIRPORT_STEMS.get(iata, (iata.lower(),)))
            if not has_city:
                continue

            # 1. Если в посте явно сообщается о снятии ограничений (эмодзи 🟢 или текст из любых источников)
            if "🟢" in text or any(cw in txt_low for cw in cancel_words):
                restriction_flag = 0
                matched_snippet = text[:160]
                break

            # 2. Проверяем наличие эмодзи светофора ИЛИ связки авиационных слов + слов об ограничениях
            has_emoji_alert = any(em in text for em in ("🔴", "⛔", "❌", "🟡", "🟠"))
            has_text_alert = any(aw in txt_low for aw in aviation_words) and any(rw in txt_low for rw in restriction_words)

            if has_emoji_alert or has_text_alert:
                restriction_flag = 1
                matched_snippet = text[:160]
                break


        record = {
            "airport_iata": iata,
            "airport_icao": info["icao"],
            "airport_name": info["name"],
            **weather,
            "airspace_restriction_flag": restriction_flag,
            "news_snippet": matched_snippet,
            "scraped_at": datetime.now(timezone.utc).isoformat()
        }
        results.append(record)
    return results

if __name__ == "__main__":
    data = collect_all_airport_conditions()
    print(json.dumps(data[:5], ensure_ascii=False, indent=2))