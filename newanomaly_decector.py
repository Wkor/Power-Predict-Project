import numpy as np
import pandas as pd

# Параметры детектора (можно менять под свою подстанцию)
Z_THRESHOLD = 3.5   # порог Z-score для SHOCK
CUSUM_K = 0.75      # допуск CUSUM
CUSUM_H = 5.0       # порог срабатывания CUSUM
HISTORY_DAYS = 8    # сколько предыдущих точек той же группы брать как историю


def detect_anomalies_detailed(current_hour_q: np.ndarray,
                              history_q: np.ndarray,
                              z_threshold: float = Z_THRESHOLD,
                              cusum_k: float = CUSUM_K,
                              cusum_h: float = CUSUM_H) -> list:
    """
    Низкоуровневая функция детектирования аномалий для одного часа.

    Алгоритм:
      1. По истории считает робастные оценки: медиану (центр) и MAD*1.4826 (масштаб).
      2. Для каждой точки текущего часа считает Z-score.
      3. Если |Z| > z_threshold -> SHOCK (импульсная аномалия).
      4. Иначе обновляет CUSUM-счётчики. Если счётчик > cusum_h -> DRIFT_UP / DRIFT_DOWN.

    Returns:
        list of tuples: [(index, anomaly_type, z_score), ...]
    """
    if len(history_q) < 5:
        return []

    # Робастные оценки центра и масштаба
    median_q = np.median(history_q)
    mad = np.median(np.abs(history_q - median_q))
    sigma = max(1.4826 * mad, 1e-6)  # защита от деления на ноль

    z_scores = (current_hour_q - median_q) / sigma

    anomalies = []
    cusum_plus = 0.0
    cusum_minus = 0.0

    for i, z in enumerate(z_scores):
        anomaly_type = None

        # 1) Резкая импульсная аномалия
        if abs(z) > z_threshold:
            anomaly_type = 'SHOCK'
            cusum_plus = 0.0
            cusum_minus = 0.0
        else:
            # 2) Кумулятивное накопление дрейфа
            cusum_plus = max(0.0, cusum_plus + z - cusum_k)
            cusum_minus = max(0.0, cusum_minus - z - cusum_k)

            if cusum_plus > cusum_h:
                anomaly_type = 'DRIFT_UP'
                cusum_plus = 0.0
                cusum_minus = 0.0
            elif cusum_minus > cusum_h:
                anomaly_type = 'DRIFT_DOWN'
                cusum_plus = 0.0
                cusum_minus = 0.0

        if anomaly_type:
            anomalies.append((i, anomaly_type, float(z)))

    return anomalies


def detect_anomalies(df: pd.DataFrame,
                     value_col: str = 'load_mw',
                     history_days: int = HISTORY_DAYS,
                     z_threshold: float = Z_THRESHOLD,
                     cusum_k: float = CUSUM_K,
                     cusum_h: float = CUSUM_H) -> pd.DataFrame:
    """
    Высокоуровневая функция детектирования аномалий в DataFrame.

    Для каждой точки собирает историю по (day_of_week, hour) из предыдущих
    history_days точек той же группы и применяет MAD + CUSUM детектор.

    Args:
        df: DataFrame с колонками timestamp, day_of_week, hour, value_col
        value_col: название колонки со значениями
        history_days: размер истории (в точках той же группы)
        z_threshold, cusum_k, cusum_h: параметры детектора

    Returns:
        DataFrame с аномалиями:
        [timestamp, day_of_week, hour, value, anomaly_type, z_score]
    """
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    required_cols = {'timestamp', 'day_of_week', 'hour', value_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"В DataFrame отсутствуют колонки: {missing}")

    results = []

    # Группируем по (день_недели, час) — это и есть наши "похожие дни"
    for (dow, hour), group in df.groupby(['day_of_week', 'hour']):
        group_sorted = group.sort_values('timestamp')
        values = group_sorted[value_col].values
        timestamps = group_sorted['timestamp'].values

        # Для каждой точки берём предыдущие history_days точек как историю
        for i in range(history_days, len(values)):
            history_values = values[i - history_days:i]
            current_value = values[i]

            anomalies = detect_anomalies_detailed(
                np.array([current_value]),
                history_values,
                z_threshold=z_threshold,
                cusum_k=cusum_k,
                cusum_h=cusum_h
            )

            for idx, atype, z in anomalies:
                results.append({
                    'timestamp': timestamps[i],
                    'day_of_week': int(dow),
                    'hour': int(hour),
                    'value': float(current_value),
                    'anomaly_type': atype,
                    'z_score': float(z)
                })

    columns = ['timestamp', 'day_of_week', 'hour', 'value', 'anomaly_type', 'z_score']
    if not results:
        return pd.DataFrame(columns=columns)

    return pd.DataFrame(results, columns=columns).sort_values('timestamp').reset_index(drop=True)
