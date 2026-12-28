import os

import mlflow
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from xgboost import XGBRegressor

PROCESSED_DATA_PATH = "data/processed/processed_aqi.csv"
PARAMS_PATH = "params.yaml"
EXPERIMENT_NAME = "hcmc-aqi-forecasting"

# Các features PHẢI khớp với `AQIInputFeature` trong schemas.py
FEATURES = [
    'temperature', 'humidity', 'co_lag_1h', 'no2_lag_1h', 'o3_lag_1h',
    'pm25_lag_1h', 'pm25_rolling_3h_mean', 'hour_of_day',
    'day_of_week', 'month_of_year'
]
TARGET = 'target_pm25_next_1h'
HORIZON = pd.Timedelta(hours=1) # target time minus row time

# Persistence baselines: the forecast is the latest PM2.5 value.
BASELINES = {
    "baseline_lag1": "pm25_lag_1h", # t-1: the newest value the model may see
    "baseline_current": "PM2.5",    # t: one hour newer than what the model may see
}

def load_params():
    """Tải tham số từ params.yaml"""
    with open(PARAMS_PATH, 'r') as f:
        return yaml.safe_load(f)

def split_by_time(df: pd.DataFrame, validation_size: float, test_size: float):
    """
    Chia train / validation / test theo giờ, chung một mốc cho mọi trạm.

    A row whose target hour is already in the next part is dropped, so neither training nor early
    stopping sees a PM2.5 value measured in a later part.
    """
    hours = df['timestamp'].drop_duplicates().sort_values().reset_index(drop=True)
    n_test = round(len(hours) * test_size)
    n_validation = round(len(hours) * validation_size)
    n_train = len(hours) - n_validation - n_test
    if min(n_train, n_validation, n_test) < 1:
        raise ValueError(f"Not enough hours for a train/validation/test split: {len(hours)}")
    validation_start = hours[n_train]
    test_start = hours[n_train + n_validation]

    target_time = df['timestamp'] + HORIZON
    train = df[target_time < validation_start]
    validation = df[(df['timestamp'] >= validation_start) & (target_time < test_start)]
    test = df[df['timestamp'] >= test_start]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("One part of the train/validation/test split is empty")
    return train, validation, test

def regression_metrics(y_true, y_pred, prefix: str = "") -> dict[str, float]:
    return {
        f"{prefix}rmse": float(root_mean_squared_error(y_true, y_pred)),
        f"{prefix}mae": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}r2": float(r2_score(y_true, y_pred)),
    }

def run_training(
    mlflow_tracking_uri: str,
    experiment_name: str,
    processed_path: str = PROCESSED_DATA_PATH,
) -> str | None:
    """
    Hàm chính để chạy pipeline đào tạo và log bằng MLflow.
    Trả về run_id nếu thành công.
    """
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)

    # Tải dữ liệu và tham số
    print("Loading processed data...")
    df = pd.read_csv(processed_path, parse_dates=['timestamp'])
    params = load_params().get("train", {})

    split_params = {
        "validation_size": params.get("validation_size", 0.15),
        "test_size": params.get("test_size", 0.2),
    }
    model_params = {
        "n_estimators": params.get("n_estimators", 100),
        "max_depth": params.get("max_depth", 6),
        "learning_rate": params.get("learning_rate", 0.1),
        "early_stopping_rounds": params.get("early_stopping_rounds", 10),
        "random_state": params.get("seed", 42),
    }

    # Time-series data không nên xáo trộn
    train, validation, test = split_by_time(df, **split_params)

    with mlflow.start_run() as run:
        print(f"Starting MLflow run: {run.info.run_id}")
        mlflow.log_params(model_params | split_params)
        for name, part in {"train": train, "validation": validation, "test": test}.items():
            mlflow.log_params({
                f"{name}_rows": len(part),
                f"{name}_first_hour": str(part['timestamp'].min()),
                f"{name}_last_hour": str(part['timestamp'].max()),
            })

        model = XGBRegressor(**model_params)

        # Early stopping chỉ nhìn thấy validation; test chỉ dùng để tính metrics cuối cùng
        model.fit(
            train[FEATURES], train[TARGET],
            eval_set=[(validation[FEATURES], validation[TARGET])],
            verbose=False
        )

        # Các metrics này rất quan trọng cho dự báo [31, 32, 13]
        y_test = test[TARGET]
        metrics = regression_metrics(y_test, model.predict(test[FEATURES]))
        for name, column in BASELINES.items():
            metrics |= regression_metrics(y_test, test[column], prefix=f"{name}_")

        mlflow.log_metrics(metrics | {"best_iteration": model.best_iteration})
        mlflow.xgboost.log_model(model, name="model", input_example=train[FEATURES].head(5))
        print(f"Model trained. RMSE: {metrics['rmse']:.4f}, R2: {metrics['r2']:.4f}")
        print(f"Persistence baseline (PM2.5 at t-1). RMSE: {metrics['baseline_lag1_rmse']:.4f}")

        return run.info.run_id

if __name__ == "__main__":
    run_training(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"), EXPERIMENT_NAME)
