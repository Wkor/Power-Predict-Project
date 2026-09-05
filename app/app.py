import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.data_loader import load_and_clean
from src.feature_engineer import generate_features
from src.forecast_model import train_and_predict, FEATURE_COLS, TARGET_COL
from src.anomaly_detector import detect_anomalies

st.set_page_config(page_title="Автоматизированный комплекс: прогноз и аномалии")
st.title("Прототип автоматизированного комплекса")
st.caption("Прогноз пиковых нагрузок и детекция аномалий (Нижегородская область)")

uploaded_file = st.file_uploader("Загрузите CSV с данными (timestamp, load_mw, temperature, is_holiday)", type=["csv"])

if uploaded_file is not None:
    with st.spinner("Обработка данных..."):
        df = load_and_clean(uploaded_file)
        df_feat = generate_features(df)
        model, forecast, X_val, y_val = train_and_predict(df_feat, horizon_hours=24)
        
        # Для демонстрации аномалий используем валидацию (факт vs прогноз модели)
        y_pred_val = model.predict(X_val)
        report, anomalies = detect_anomalies(y_val, pd.Series(y_pred_val, index=y_val.index))
        
        st.success("Расчёт завершён!")
        
        # График прогноза
        fig, ax = plt.subplots(figsize=(10, 4))
        last_ts = df_feat['timestamp'].iloc[-1]
        future_ts = pd.date_range(start=last_ts + pd.Timedelta(hours=1), periods=24, freq='h')
        ax.plot(df_feat['timestamp'], df_feat[TARGET_COL], label="Факт", linewidth=1)
        ax.plot(future_ts, forecast, label="Прогноз (24 ч)", color='red', linewidth=2)
        ax.set_xlabel("Время")
        ax.set_ylabel("Нагрузка, МВт")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        
        # Топ‑3 пиковых часа в прогнозе
        top_peaks = sorted(zip(future_ts, forecast), key=lambda x: x[1], reverse=True)[:3]
        st.subheader("Ожидаемые пиковые часы (топ‑3)")
        for ts, val in top_peaks:
            st.write(f"{ts.strftime('%Y-%m-%d %H:%M')} — {val:.2f} МВт")
        
        # Аномалии
        if len(anomalies) > 0:
            st.subheader(f"Выявлено аномалий: {len(anomalies)}")
            st.dataframe(anomalies[['true', 'pred', 'residual', 'z_score']].head(10))
        else:
            st.info("Аномалий не обнаружено.")
        
        # Метрики
        from sklearn.metrics import mean_absolute_error, root_mean_squared_error
        mae = mean_absolute_error(y_val, y_pred_val)
        rmse = root_mean_squared_error(y_val, y_pred_val)
        st.metric("MAE (на валидации)", f"{mae:.2f} МВт")
        st.metric("RMSE (на валидации)", f"{rmse:.2f} МВт")
