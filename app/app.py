# app/app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# Импорт наших модулей
from src.production_data_manager import load_and_clean
from src.meteo_data_manager import get_meteo_data
from src.feature_engineer import FeatureEngineer
from src.forecast_model import Forecaster
from src.anomaly_detector import detect_anomalies

st.set_page_config(page_title="Прогноз и аномалии", layout="wide")
st.title("📈 Прогноз нагрузки и поиск аномалий")

# --- КОНФИГУРАЦИЯ ---
LATITUDE = 52.52
LONGITUDE = 56.45
HORIZON_HOURS = 24

# --- UI ЭЛЕМЕНТЫ ---
uploaded_file = st.file_uploader("Загрузите CSV файл (колонки: 'timestamp', 'load_mw')", type=["csv"])

if uploaded_file is not None:
    try:
        with st.spinner("Обработка данных и обучение модели..."):
            # 1. Загрузка сырых данных
            df_raw = load_and_clean(uploaded_file)
            
            # 2. Загрузка погоды (на весь период + прогноз на завтра)
            start_date = df_raw['timestamp'].min().strftime('%Y-%m-%d')
            end_date = (df_raw['timestamp'].max() + pd.Timedelta(days=2)).strftime('%Y-%m-%d')
            
            # Историческая погода
            weather_hist = get_meteo_data(LATITUDE, LONGITUDE, start_date, df_raw['timestamp'].max().strftime('%Y-%m-%d'), forecastable=False)
            # Прогнозная погода (на завтра)
            weather_forecast = get_meteo_data(LATITUDE, LONGITUDE, df_raw['timestamp'].max().strftime('%Y-%m-%d'), end_date, forecastable=True)
            
            # Объединяем погоду
            weather_df = pd.concat([weather_hist, weather_forecast]).drop_duplicates(subset=['timestamp']).reset_index(drop=True)
            
            # 3. Мерджим сырые данные с погодой (ИСПРАВЛЕНИЕ БАГА!)
            df_merged = pd.merge(df_raw, weather_df, on='timestamp', how='left')
            df_merged['temperature_2m'] = df_merged['temperature_2m'].ffill()
            
            # 4. Генерация фич для обучения
            df_feat = FeatureEngineer.generate_batch_features(df_merged)
            
            # 5. Обучение модели (с кэшированием)
            @st.cache_resource(show_spinner="Обучение модели...")
            def train_model(df):
                forecaster = Forecaster()
                model, X_val, y_val = forecaster.train(df)
                return forecaster, X_val, y_val

            forecaster, X_val, y_val = train_model(df_feat)
            
            # 6. Прогноз на валидации и метрики
            y_pred_val = forecaster.model.predict(X_val)
            mae = mean_absolute_error(y_val, y_pred_val)
            rmse = root_mean_squared_error(y_val, y_pred_val)
            
            # 7. Авторегрессионный прогноз на будущее
            # Для прогноза нам нужна история с фичами и весь датасет погоды
            forecast_future = forecaster.predict_autoregressive(df_feat, weather_df, horizon_hours=HORIZON_HOURS)
            
        # --- ОТРИСОВКА РЕЗУЛЬТАТОВ ---
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Метрики качества (Validation)")
            st.metric("MAE", f"{mae:.2f} МВт")
        with col2:
            st.metric("RMSE", f"{rmse:.2f} МВт")
            
        # График валидации
        st.subheader("Качество прогноза на валидации")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(y_val.index, y_val.values, label='Факт', linewidth=2)
        ax.plot(y_val.index, y_pred_val, label='Прогноз', linestyle='--')
        ax.fill_between(y_val.index, y_pred_val - rmse, y_pred_val + rmse, color='gray', alpha=0.2, label='± RMSE')
        ax.set_xlabel("Время")
        ax.set_ylabel("Нагрузка (МВт)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        
        # График будущего прогноза
        st.subheader(f"Прогноз на ближайшие {HORIZON_HOURS} часов")
        last_time = df_feat['timestamp'].iloc[-1]
        future_times = pd.date_range(start=last_time + pd.Timedelta(hours=1), periods=HORIZON_HOURS, freq='h')
        
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        # Берем последние 48 часов факта для контекста
        context_hours = 48
        ax2.plot(df_feat['timestamp'].iloc[-context_hours:], df_feat['load_mw'].iloc[-context_hours:], label='Факт (история)', color='blue')
        ax2.plot(future_times, forecast_future, label=f'Прогноз (+{HORIZON_HOURS}h)', color='red', linestyle='--')
        ax2.set_xlabel("Время")
        ax2.set_ylabel("Нагрузка (МВт)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        st.pyplot(fig2)

        # Аномалии на валидации
        st.subheader("Обнаруженные аномалии (на валидации)")
        report, anomalies = detect_anomalies(y_val, pd.Series(y_pred_val, index=y_val.index))
        if not anomalies.empty:
            st.dataframe(anomalies)
        else:
            st.info("Аномалий не обнаружено.")

    except Exception as e:
        st.error(f"Произошла ошибка: {e}")
        st.exception(e)