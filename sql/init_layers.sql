CREATE SCHEMA IF NOT EXISTS raw_layer;
CREATE SCHEMA IF NOT EXISTS cleaned_layer;
CREATE SCHEMA IF NOT EXISTS enriched_layer;
CREATE SCHEMA IF NOT EXISTS features_layer;

CREATE TABLE IF NOT EXISTS raw_layer.flights_raw (
    flight_id VARCHAR(50) PRIMARY KEY,
    flight_date DATE,
    airline VARCHAR(10),
    origin VARCHAR(10),
    dest VARCHAR(10),
    sched_dep_hour INT,
    distance_km INT,
    connection_time_min INT,
    dep_delay_min FLOAT,
    cancelled INT,
    loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS raw_layer.airport_conditions_raw (
    id SERIAL PRIMARY KEY,
    airport_iata VARCHAR(10),
    airport_icao VARCHAR(10),
    temp_c FLOAT,
    wind_speed_ms FLOAT,
    visibility_m INT,
    precipitation_mm FLOAT,
    metar_raw TEXT,
    airspace_restriction_flag INT,
    news_snippet TEXT,
    scraped_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS cleaned_layer.flights_cleaned (
    flight_id VARCHAR(50) PRIMARY KEY,
    flight_date DATE NOT NULL,
    day_of_week INT NOT NULL,
    month INT NOT NULL,
    airline VARCHAR(10) NOT NULL,
    origin VARCHAR(10) NOT NULL,
    dest VARCHAR(10) NOT NULL,
    sched_dep_hour INT NOT NULL,
    distance_km INT NOT NULL,
    connection_time_min INT NOT NULL,
    dep_delay_min FLOAT NOT NULL,
    is_disrupted INT NOT NULL
);

CREATE TABLE IF NOT EXISTS enriched_layer.flights_enriched (
    flight_id VARCHAR(50) PRIMARY KEY,
    flight_date DATE,
    day_of_week INT,
    month INT,
    airline VARCHAR(10),
    origin VARCHAR(10),
    dest VARCHAR(10),
    sched_dep_hour INT,
    distance_km INT,
    connection_time_min INT,
    origin_wind_ms FLOAT,
    origin_visibility_m INT,
    origin_precip_mm FLOAT,
    airspace_restriction_flag INT,
    is_disrupted INT
);

CREATE TABLE IF NOT EXISTS features_layer.airport_stats_store (
    airport_iata VARCHAR(10) PRIMARY KEY,
    avg_delay_min FLOAT,
    disruption_rate FLOAT,
    restriction_frequency FLOAT,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS features_layer.ml_features (
    flight_id VARCHAR(50) PRIMARY KEY,
    airline_encoded INT,
    origin_encoded INT,
    dest_encoded INT,
    day_of_week INT,
    month INT,
    sched_dep_hour INT,
    is_night_or_morning_peak INT,
    distance_km INT,
    connection_time_min INT,
    tight_connection_flag INT,
    origin_wind_ms FLOAT,
    origin_visibility_m INT,
    origin_precip_mm FLOAT,
    bad_weather_index FLOAT,
    airspace_restriction_flag INT,
    origin_hist_disruption_rate FLOAT,
    target_disrupted INT
);

CREATE OR REPLACE FUNCTION features_layer.refresh_airport_stats()
RETURNS VOID AS $$
BEGIN
    INSERT INTO features_layer.airport_stats_store (airport_iata, avg_delay_min, disruption_rate, restriction_frequency, updated_at)
    SELECT 
        c.origin AS airport_iata,
        ROUND(AVG(c.dep_delay_min)::numeric, 2) AS avg_delay_min,
        ROUND(AVG(c.is_disrupted)::numeric, 4) AS disruption_rate,
        ROUND(AVG(e.airspace_restriction_flag)::numeric, 4) AS restriction_frequency,
        CURRENT_TIMESTAMP
    FROM cleaned_layer.flights_cleaned c
    JOIN enriched_layer.flights_enriched e ON c.flight_id = e.flight_id
    GROUP BY c.origin
    ON CONFLICT (airport_iata) DO UPDATE SET
        avg_delay_min = EXCLUDED.avg_delay_min,
        disruption_rate = EXCLUDED.disruption_rate,
        restriction_frequency = EXCLUDED.restriction_frequency,
        updated_at = CURRENT_TIMESTAMP;
END;
$$ LANGUAGE plpgsql;