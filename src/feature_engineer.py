
import pandas as pd
import numpy as np

def generate_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    # Календарные признаки
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek  # 0=Пн, 6=Вс
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['month'] = df['timestamp'].dt.month
    
    # Лаги: вчера, неделю назад
    df['lag_24h'] = df['load_mw'].shift(24)
    df['lag_168h'] = df['load_mw'].shift(168)
    
    # Скользящие средние и std
    df['roll_mean_6h'] = df['load_mw'].rolling(window=6).mean()
    df['roll_std_6h'] = df['load_mw'].rolling(window=6).std()
    df['roll_mean_24h'] = df['load_mw'].rolling(window=24).mean()
    
    # Температура и её отклонение от скользящего среднего
    if 'temperature' in df.columns:
        df['temp_deviation'] = df['temperature'] - df['temperature'].rolling(window=24).mean()
    else:
        df['temperature'] = 20.0
        df['temp_deviation'] = 0.0
    
    # Убираем строки с NaN после лагов и скользящих
    df = df.dropna()
    
    return df
