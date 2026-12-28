import mlflow
import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def restore_tracking_uri():
    """Tracking URI của MLflow là biến toàn cục: trả lại giá trị cũ sau mỗi test."""
    before = mlflow.get_tracking_uri()
    yield
    mlflow.set_tracking_uri(before)


def make_raw(hours: int = 400, stations: int = 2, start: str = "2021-02-01 00:00:00") -> pd.DataFrame:
    """Dữ liệu giả lập theo giờ, cùng tên cột với file thô. Không phải số đo thật."""
    rng = np.random.default_rng(0)
    timestamps = pd.date_range(start, periods=hours, freq="h")
    frames = []
    for station in range(1, stations + 1):
        daily = np.sin(2 * np.pi * timestamps.hour / 24)
        frames.append(pd.DataFrame({
            "date": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
            "Station_No": station,
            "PM2.5": 20 * station + 8 * daily + rng.normal(0, 1, hours),
            "CO": 500 + rng.normal(0, 20, hours),
            "NO2": 50 + rng.normal(0, 5, hours),
            "O3": 40 + rng.normal(0, 5, hours),
            "Temperature": 28 + 4 * daily,
            "Humidity": 70 - 10 * daily,
        }))
    return pd.concat(frames, ignore_index=True)
