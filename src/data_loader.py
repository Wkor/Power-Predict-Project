
import pandas as pd

def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    
    # Приводим время
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Заполняем пропуски в нагрузке линейной интерполяцией
    if 'load_mw' in df.columns:
        df['load_mw'] = df['load_mw'].interpolate(method='linear')
    
    # Если нет is_holiday — делаем 0
    if 'is_holiday' not in df.columns:
        df['is_holiday'] = 0
    
    return df
