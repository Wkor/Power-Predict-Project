import lightgbm as lgb
import optuna
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.feature_engineer import FeatureEngineer


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, tau: float = 0.90) -> float:
    """Pinball (quantile) loss — целевая функция для квантильной регрессии."""
    e = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.mean(np.maximum(tau * e, (tau - 1.0) * e)))


class Forecaster:
    """Инкапсулирует логику обучения (Optuna + квантильный LightGBM) и прогнозирования."""

    CATEGORICAL_FEATURES = ['is_weekend', 'day_of_week', 'month', 'hour']

    def __init__(self, tau: float = 0.90, n_trials: int = 100, n_cv_splits: int = 5):
        self.tau = tau
        self.n_trials = n_trials
        self.n_cv_splits = n_cv_splits
        self.model = None          # lgb.Booster
        self.best_params = None
        self.feature_cols = FeatureEngineer.FEATURE_COLS
        self.target_col = FeatureEngineer.TARGET_COL

    # -------------------------------------------------------------
    #  Optuna objective
    # -------------------------------------------------------------
    def _objective(self, trial: optuna.Trial, X: pd.DataFrame, y: pd.Series,
                   tscv: TimeSeriesSplit) -> float:
        params = {
            'num_leaves':         trial.suggest_int('num_leaves', 20, 300),
            'max_depth':          trial.suggest_int('max_depth', 3, 12),
            'min_data_in_leaf':   trial.suggest_int('min_data_in_leaf', 50, 500),

            'subsample':          trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree':   trial.suggest_float('colsample_bytree', 0.5, 1.0),

            'lambda_l1':          trial.suggest_float('lambda_l1',  1e-8, 10.0, log=True),
            'lambda_l2':          trial.suggest_float('lambda_l2',  1e-8, 10.0, log=True),

            'learning_rate':      trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
            'num_iterations':     trial.suggest_int('num_iterations', 100, 1000),

            'objective':   'quantile',
            'alpha':       self.tau,

            'verbosity':   -1,
            'n_jobs':      -1,
            'random_state': 42,
        }

        all_val_preds = []
        all_val_true  = []

        for train_idx, val_idx in tscv.split(X):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            train_data = lgb.Dataset(
                X_tr, label=y_tr,
                categorical_feature=self.CATEGORICAL_FEATURES,
                free_raw_data=False,
            )
            val_data = lgb.Dataset(
                X_val, label=y_val, reference=train_data,
                free_raw_data=False,
            )

            model = lgb.train(
                params,
                train_data,
                valid_sets=[val_data],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )

            all_val_preds.extend(model.predict(X_val))
            all_val_true.extend(y_val.values)

        return pinball_loss(np.array(all_val_true), np.array(all_val_preds), tau=self.tau)

    # -------------------------------------------------------------
    #  Обучение
    # -------------------------------------------------------------
    def train(self, df: pd.DataFrame, optuna_verbosity: int = -1):
        """
        Optuna-тюнинг + финальное обучение на всех данных.
        Возвращает (model, X_val, y_val) — последние fold для отчёта.
        """
        X = df[self.feature_cols].copy()
        y = df[self.target_col]

        # 1) Optuna search
        optuna.logging.set_verbosity(optuna_verbosity)
        study = optuna.create_study(direction='minimize')
        tscv = TimeSeriesSplit(n_splits=self.n_cv_splits)
        # study.optimize(
        #     lambda trial: self._objective(trial, X, y, tscv),
        #     n_trials=self.n_trials,
        # )
        
        # self.best_params = study.best_params
        self.best_params = {'num_leaves': 219, 'max_depth': 7, 'min_data_in_leaf': 69, 'subsample': 0.5476571444700772, 'colsample_bytree': 0.8388742918356915, 'lambda_l1': 4.573243115766528e-07, 'lambda_l2': 1.76091835891416e-07, 'learning_rate': 0.03299770487316091, 'num_iterations': 853}

        # 2) Финальные параметры
        final_params = {
            'num_leaves':         self.best_params['num_leaves'],
            'max_depth':          self.best_params['max_depth'],
            'min_data_in_leaf':   self.best_params['min_data_in_leaf'],
            'subsample':          self.best_params['subsample'],
            'colsample_bytree':   self.best_params['colsample_bytree'],
            'lambda_l1':          self.best_params['lambda_l1'],
            'lambda_l2':          self.best_params['lambda_l2'],
            'learning_rate':      self.best_params['learning_rate'],
            'num_iterations':     self.best_params['num_iterations'],

            'objective':    'quantile',
            'alpha':        self.tau,
            'verbosity':    -1,
            'n_jobs':       -1,
            'random_state': 42,
        }

        # 3) Финальное обучение с TimeSeriesSplit (последний fold — для отчёта)
        last_train_idx, last_val_idx = list(tscv.split(X))[-1]
        X_tr, X_val = X.iloc[last_train_idx], X.iloc[last_val_idx]
        y_tr, y_val = y.iloc[last_train_idx], y.iloc[last_val_idx]

        train_data = lgb.Dataset(
            X_tr, label=y_tr,
            categorical_feature=self.CATEGORICAL_FEATURES,
        )
        val_data = lgb.Dataset(
            X_val, label=y_val, reference=train_data,
        )

        self.model = lgb.train(
            final_params,
            train_data,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )

        return self.model, X_val, y_val

    # -------------------------------------------------------------
    #  Авторегрессионный прогноз
    # -------------------------------------------------------------
    def predict_autoregressive(self, history_df: pd.DataFrame,
                               weather_df: pd.DataFrame,
                               horizon_hours: int = 24) -> list:
        if self.model is None:
            raise ValueError("Модель не обучена. Сначала вызовите train().")

        df_history = history_df.copy()
        current_time = pd.to_datetime(df_history['timestamp'].iloc[-1])
        forecast = []

        for _ in range(horizon_hours):
            current_time += pd.Timedelta(hours=1)

            next_features = FeatureEngineer.generate_single_step_features(
                df_history, current_time, weather_df
            )
            x_pred = next_features[self.feature_cols].values.reshape(1, -1)

            # lgb.Booster.predict принимает numpy array
            pred = float(self.model.predict(x_pred)[0])
            forecast.append(pred)

            new_row = next_features.copy()
            new_row[self.target_col] = pred
            df_history = pd.concat(
                [df_history, new_row.to_frame().T], ignore_index=True
            )

        return forecast
