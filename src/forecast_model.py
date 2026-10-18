# src/forecast_model.py
import lightgbm as lgb
from sklearn.model_selection import train_test_split
import pandas as pd
from src.feature_engineer import FeatureEngineer

class Forecaster:
    """Инкапсулирует логику обучения и прогнозирования."""
    
    def __init__(self):
        self.model = None
        self.feature_cols = FeatureEngineer.FEATURE_COLS
        self.target_col = FeatureEngineer.TARGET_COL

    def train(self, df: pd.DataFrame):
        """Обучение модели."""
        X = df[self.feature_cols]
        y = df[self.target_col]
        
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        
        self.model = lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=-1,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
        )
        self.model.fit(X_train, y_train)
        
        return self.model, X_val, y_val

    def predict_autoregressive(self, history_df: pd.DataFrame, weather_df: pd.DataFrame, horizon_hours: int = 24):
        """
        Авторегрессионный прогноз на horizon_hours шагов вперед.
        """
        if self.model is None:
            raise ValueError("Модель не обучена. Сначала вызовите train().")
            
        # Буфер истории должен содержать все нужные колонки
        df_history = history_df.copy()
        current_time = pd.to_datetime(df_history['timestamp'].iloc[-1])
        forecast = []
        
        for _ in range(horizon_hours):
            current_time += pd.Timedelta(hours=1)
            
            # Генерируем фичи для следующего шага
            next_features = FeatureEngineer.generate_single_step_features(
                df_history, current_time, weather_df
            )
            
            # Прогноз
            x_pred = next_features[self.feature_cols].values.reshape(1, -1)
            pred = self.model.predict(x_pred)[0]
            forecast.append(pred)
            
            # Обновляем историю для следующего шага
            new_row = next_features.copy()
            new_row[self.target_col] = pred
            
            # Используем pd.concat, но следим за индексами
            df_history = pd.concat([df_history, new_row.to_frame().T], ignore_index=True)
            
        return forecast