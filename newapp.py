import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.production_data_manager import load_and_clean
from src.meteo_data_manager import get_meteo_data
from src.feature_engineer import FeatureEngineer
from src.forecast_model import Forecaster, pinball_loss
from src.anomaly_detector import detect_anomalies, HISTORY_DAYS

st.set_page_config(page_title="Прогноз и аномалии", layout="wide")
st.title("📈 Прогноз нагрузки и поиск аномалий")

# --- КОНФИГУРАЦИЯ ---
LATITUDE      = 52.52
LONGITUDE     = 56.45
HORIZON_HOURS = 24
TAU           = 0.90     # квантиль (чем выше — тем консервативнее прогноз)
N_TRIALS      = 100      # количество итераций Optuna

# Цвета/маркеры для типов аномалий
ANOMALY_STYLES = {
    'SHOCK':      {'color': 'red',    'marker': 'o', 'label': 'SHOCK'},
    'DRIFT_UP':   {'color': 'orange', 'marker': '^', 'label': 'DRIFT UP'},
    'DRIFT_DOWN': {'color': 'purple', 'marker': 'v', 'label': 'DRIFT DOWN'},
}


# --- НОВЫЕ МЕТРИКИ ---
def wape_under(y: np.ndarray, p: np.ndarray) -> float:
    """Недооценка: насколько факт оказался выше прогноза (%)."""
    y, p = np.asarray(y), np.asarray(p)
    mask = y > p
    denom = np.sum(y[mask])
    return float(np.sum(y[mask] - p[mask]) / denom * 100) if denom > 0 else 0.0


def wape_over(y: np.ndarray, p: np.ndarray) -> float:
    """Переоценка: насколько прогноз оказался выше факта (%)."""
    y, p = np.asarray(y), np.asarray(p)
    mask = p > y
    denom = np.sum(p[mask])
    return float(np.sum(p[mask] - y[mask]) / denom * 100) if denom > 0 else 0.0


# --- UI ---
uploaded_file = st.file_uploader(
    "Загрузите CSV файл (колонки: 'timestamp', 'load_mw')", type=["csv"]
)

if uploaded_file is not None:
    try:
        with st.spinner("Обработка данных и обучение модели..."):
            # 1. Сырые данные
            df_raw = load_and_clean(uploaded_file)

            # 2. Погода
            start_date = df_raw['timestamp'].min().strftime('%Y-%m-%d')
            end_date   = (df_raw['timestamp'].max() + pd.Timedelta(days=2)).strftime('%Y-%m-%d')

            weather_hist = get_meteo_data(
                LATITUDE, LONGITUDE, start_date,
                df_raw['timestamp'].max().strftime('%Y-%m-%d'),
                forecastable=False,
            )
            weather_forecast = get_meteo_data(
                LATITUDE, LONGITUDE,
                df_raw['timestamp'].max().strftime('%Y-%m-%d'),
                end_date,
                forecastable=True,
            )
            weather_df = (
                pd.concat([weather_hist, weather_forecast])
                .drop_duplicates(subset=['timestamp'])
                .reset_index(drop=True)
            )

            # 3. Мердж с погодой
            df_merged = pd.merge(df_raw, weather_df, on='timestamp', how='left')
            df_merged['temperature_2m'] = df_merged['temperature_2m'].ffill()

            # 4. Фичи
            df_feat = FeatureEngineer.generate_batch_features(df_merged)

            # 5. Обучение с Optuna (кэшируется между запусками)
            @st.cache_resource(show_spinner="Optuna подбирает гиперпараметры...")
            def train_model(df):
                forecaster = Forecaster(tau=TAU, n_trials=N_TRIALS, n_cv_splits=5)
                model, X_val, y_val = forecaster.train(df, optuna_verbosity=-1)
                return forecaster, X_val, y_val

            forecaster, X_val, y_val = train_model(df_feat)

            # 6. Прогноз на валидации + метрики
            y_pred_val = forecaster.model.predict(X_val)
            y_val_np   = y_val.values

            w_u = wape_under(y_val_np, y_pred_val)
            w_o = wape_over(y_val_np, y_pred_val)
            pinball = pinball_loss(y_val_np, y_pred_val, tau=TAU)

            # 7. Авторегрессионный прогноз
            forecast_future = forecaster.predict_autoregressive(
                df_feat, weather_df, horizon_hours=HORIZON_HOURS
            )

        # =========================================================
        #                   ОТРИСОВКА РЕЗУЛЬТАТОВ
        # =========================================================

        # --- Метрики ---
        st.subheader("Метрики качества (Validation)")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric(
                "WAPE UNDER (недооценка)",
                f"{w_u:.2f}%",
                help="%, на который факт в среднем выше прогноза. Чем меньше — тем лучше."
            )
        with c2:
            st.metric(
                "WAPE OVER (переоценка)",
                f"{w_o:.2f}%",
                help="%, на который прогноз в среднем выше факта. "
                     "При tau=0.90 небольшая переоценка — это нормально (консервативный прогноз)."
            )
        with c3:
            st.metric("Pinball Loss", f"{pinball:.4f}")

        # --- Лучшие гиперпараметры ---
        with st.expander("Лучшие гиперпараметры Optuna"):
            st.json(forecaster.best_params)

        # --- График валидации ---
        st.subheader("Качество прогноза на валидации")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(y_val.index, y_val_np, label='Факт', linewidth=2)
        ax.plot(y_val.index, y_pred_val, label=f'Прогноз (q={TAU})', linestyle='--')
        ax.set_xlabel("Время")
        ax.set_ylabel("Нагрузка (МВт)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

        # --- График будущего прогноза ---
        st.subheader(f"Прогноз на ближайшие {HORIZON_HOURS} часов")
        last_time = df_feat['timestamp'].iloc[-1]
        future_times = pd.date_range(
            start=last_time + pd.Timedelta(hours=1),
            periods=HORIZON_HOURS, freq='h'
        )

        fig2, ax2 = plt.subplots(figsize=(10, 4))
        context_hours = 48
        ax2.plot(
            df_feat['timestamp'].iloc[-context_hours:],
            df_feat['load_mw'].iloc[-context_hours:],
            label='Факт (история)', color='blue'
        )
        ax2.plot(
            future_times, forecast_future,
            label=f'Прогноз (+{HORIZON_HOURS}h, q={TAU})',
            color='red', linestyle='--'
        )
        ax2.set_xlabel("Время")
        ax2.set_ylabel("Нагрузка (МВт)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        st.pyplot(fig2)

        # =========================================================
        #          АНОМАЛИИ В ФАКТИЧЕСКИХ ДАННЫХ (MAD + CUSUM)
        # =========================================================
        st.subheader("🔍 Аномалии в фактических данных")

        @st.cache_data(show_spinner="Поиск аномалий в истории...")
        def _detect_cached(df, value_col, history_days):
            return detect_anomalies(df, value_col=value_col, history_days=history_days)

        anomalies_df = _detect_cached(df_feat, 'load_mw', HISTORY_DAYS)

        if not anomalies_df.empty:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Всего аномалий", len(anomalies_df))
            with c2:
                st.metric("SHOCK", len(anomalies_df[anomalies_df['anomaly_type'] == 'SHOCK']))
            with c3:
                st.metric(
                    "DRIFT",
                    len(anomalies_df[anomalies_df['anomaly_type'].str.startswith('DRIFT')])
                )

            last_week = df_feat['timestamp'].max() - pd.Timedelta(days=7)
            recent = anomalies_df[anomalies_df['timestamp'] >= last_week]

            st.subheader("Аномалии за последние 7 дней")
            if not recent.empty:
                st.dataframe(recent)

                fig_anom, ax_anom = plt.subplots(figsize=(12, 4))
                recent_data = df_feat[df_feat['timestamp'] >= last_week]
                ax_anom.plot(
                    recent_data['timestamp'], recent_data['load_mw'],
                    label='Факт', color='blue', alpha=0.7
                )

                for atype, style in ANOMALY_STYLES.items():
                    subset = recent[recent['anomaly_type'] == atype]
                    if not subset.empty:
                        ax_anom.scatter(
                            subset['timestamp'], subset['value'],
                            color=style['color'], marker=style['marker'],
                            s=60, label=style['label'], zorder=5
                        )

                ax_anom.set_xlabel("Время")
                ax_anom.set_ylabel("Нагрузка (МВт)")
                ax_anom.legend()
                ax_anom.grid(True, alpha=0.3)
                st.pyplot(fig_anom)
            else:
                st.info("Аномалий за последние 7 дней не обнаружено.")
        else:
            st.info("Аномалий не обнаружено.")

    except Exception as e:
        st.error(f"Произошла ошибка: {e}")
        st.exception(e)
