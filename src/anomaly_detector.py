# src/anomaly_detector.py
import numpy as np
import pandas as pd

def detect_anomalies(y_true: pd.Series, y_pred: pd.Series, z_threshold: float = 3.0):
    """Поиск аномалий на основе Z-score остатков."""
    residuals = y_true.values - y_pred.values
    
    mean_res = np.mean(residuals)
    std_res = np.std(residuals) + 1e-8  # Защита от деления на ноль
    
    z_scores = np.abs((residuals - mean_res) / std_res)
    is_anomaly = z_scores > z_threshold
    
    result = pd.DataFrame({
        'true': y_true.values,
        'pred': y_pred.values,
        'residual': residuals,
        'z_score': z_scores,
        'is_anomaly': is_anomaly.astype(int)
    }, index=y_true.index)
    
    anomalies = result[result['is_anomaly'] == 1]
    return result, anomalies