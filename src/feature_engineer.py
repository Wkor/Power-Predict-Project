# src/feature_engineer.py
import pandas as pd
import numpy as np

class FeatureEngineer:
    """Класс для генерации признаков. Соблюдает SRP."""
    
    FEATURE_COLS = [
        'hour', 'day_of_week', 'is_weekend', 'month', 'is_holiday',
        'lag_24h', 'lag_168h',
        'roll_mean_6h', 'roll_std_6h', 'roll_mean_24h',
        'temperature_2m', 'temp_deviation'
    ]
    TARGET_COL = 'load_mw'

    @staticmethod
    def generate_batch_features(df: pd.DataFrame) -> pd.DataFrame:
        """Полный пайплайн для подготовки обучающей выборки."""
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Календарные признаки
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['month'] = df['timestamp'].dt.month
        df['is_holiday'] = 0  # Заглушка
        
        # Лаги
        df['lag_24h'] = df['load_mw'].shift(24)
        df['lag_168h'] = df['load_mw'].shift(168)
        
        # Скользящие окна
        df['roll_mean_6h'] = df['load_mw'].rolling(window=6).mean()
        df['roll_std_6h'] = df['load_mw'].rolling(window=6).std()
        df['roll_mean_24h'] = df['load_mw'].rolling(window=24).mean()
        
        # Отклонение температуры
        df['temp_deviation'] = df['temperature_2m'] - df['temperature_2m'].rolling(window=24).mean()
        
        return df.dropna().reset_index(drop=True)

    @staticmethod
    def generate_single_step_features(history_df: pd.DataFrame, next_time: pd.Timestamp, weather_df: pd.DataFrame) -> pd.Series:
        """
        Генерация признаков для ОДНОГО шага авторегрессии.
        weather_df передается явно, чтобы избежать глобальных переменных.
        """
        new_row = {}
        new_row['timestamp'] = next_time
        
        # 1. Календарь
        new_row['hour'] = next_time.hour
        new_row['day_of_week'] = next_time.dayofweek
        new_row['is_weekend'] = 1 if next_time.dayofweek >= 5 else 0
        new_row['month'] = next_time.month
        new_row['is_holiday'] = 0
        
        # 2. Погода
        target_weather = weather_df[weather_df['timestamp'] == next_time]
        if not target_weather.empty:
            new_row['temperature_2m'] = target_weather['temperature_2m'].values[0]
        else:
            new_row['temperature_2m'] = history_df['temperature_2m'].iloc[-1]
            
        # Отклонение температуры
        past_23_temps = history_df['temperature_2m'].iloc[-23:].tolist()
        all_24_temps = past_23_temps + [new_row['temperature_2m']]
        new_row['temp_deviation'] = new_row['temperature_2m'] - np.mean(all_24_temps)
        
        # 3. Лаги и скользящие (берем из хвоста истории)
        new_row['lag_24h'] = history_df['load_mw'].iloc[-24]
        new_row['lag_168h'] = history_df['load_mw'].iloc[-168]
        
        new_row['roll_mean_6h'] = history_df['load_mw'].iloc[-6:].mean()
        new_row['roll_std_6h'] = history_df['load_mw'].iloc[-6:].std()
        new_row['roll_mean_24h'] = history_df['load_mw'].iloc[-24:].mean()
        
        return pd.Series(new_row)