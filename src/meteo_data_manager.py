# src/meteo_data_manager.py
import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry
import streamlit as st

@st.cache_data(show_spinner="Загрузка метео данных...")
def get_meteo_data(latitude: float, longitude: float, start: str, end: str, forecastable: bool = False) -> pd.DataFrame:
    """Получение исторических или прогнозных метео данных."""
    cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)
    
    url = "https://historical-forecast-api.open-meteo.com/v1/forecast" if forecastable else "https://archive-api.open-meteo.com/v1/archive"
    
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start,
        "end_date": end,
        "hourly": "temperature_2m",
        "timezone": "auto"
    }
    
    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]
    hourly = response.Hourly()
    hourly_temperature_2m = hourly.Variables(0).ValuesAsNumpy()
    
    df = pd.DataFrame({
        "timestamp": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        ),
        "temperature_2m": hourly_temperature_2m
    })
    
    # Убираем часовой пояс, чтобы привести к единому naive datetime формату
    df['timestamp'] = df['timestamp'].dt.tz_localize(None)
    return df