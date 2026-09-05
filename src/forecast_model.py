
import lightgbm as lgb
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

FEATURE_COLS = [
    'hour', 'day_of_week', 'is_weekend', 'month',
    'lag_24h', 'lag_168h',
    'roll_mean_6h', 'roll_std_6h', 'roll_mean_24h',
    'temperature', 'temp_deviation', 'is_holiday'
]

TARGET_COL = 'load_mw'

def train_and_predict(df: pd.DataFrame, horizon_hours: int = 24):
    df = df.dropna().reset_index(drop=True)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False  # без перемешивания для временных рядов
    )
    
    model = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Прогноз на последние N часов (имитация «завтра»)
    last_row = df.iloc[-1].copy()
    forecast = []
    current = last_row.copy()
    
    for _ in range(horizon_hours):
        x_pred = current[FEATURE_COLS].values.reshape(1, -1)
        pred = model.predict(x_pred)[0]
        forecast.append(pred)
        
        # Обновляем признаки для следующего шага (упрощённо)
        # В реальном проекте тут нужно аккуратно двигать лаги и скользящие
        current[TARGET_COL] = pred
        current['lag_24h'] = current[TARGET_COL]  # упрощение
        # остальные признаки можно пересчитать отдельно
    
    return model, forecast, X_val, y_val
