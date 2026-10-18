# src/production_data_manager.py
import pandas as pd
import streamlit as st

def load_and_clean(uploaded_file) -> pd.DataFrame:
    """Загрузка и базовая очистка производственных данных."""
    df = pd.read_csv(uploaded_file)
    
    # Проверка обязательных колонок
    required_cols = {'timestamp', 'load_mw'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"В файле отсутствуют обязательные колонки: {required_cols}")
    
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Базовая очистка (например, удаление явных выбросов или пропусков)
    df = df.dropna(subset=['load_mw'])
    return df