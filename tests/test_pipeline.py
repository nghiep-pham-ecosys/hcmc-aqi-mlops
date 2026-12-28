"""Chạy pipeline thật trên dữ liệu giả lập, với MLflow thật trên SQLite trong thư mục tạm."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient
from sklearn.metrics import root_mean_squared_error
from xgboost import XGBRegressor

from src.api.main import app
from src.pipeline import train
from src.pipeline.preprocess import create_features
from src.pipeline.run_local import MODEL_NAME, main

from .conftest import make_raw
from .test_api import valid_input

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning") # MLflow stages


@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory):
    """Một lần chạy run_local đầy đủ; ghi lại dữ liệu mà fit() nhận được."""
    folder = tmp_path_factory.mktemp("run")
    make_raw().to_csv(folder / "raw.csv", index=False)
    seen = {}
    real_fit = XGBRegressor.fit

    def fit(self, X, y, eval_set=None, **kwargs):
        seen.update(train=X.index, validation=eval_set[0][0].index, eval_sets=len(eval_set))
        return real_fit(self, X, y, eval_set=eval_set, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(folder) # mlruns/ được tạo trong thư mục hiện tại
        patch.setattr(train, "PARAMS_PATH", str(ROOT / "params.yaml"))
        patch.setattr(XGBRegressor, "fit", fit)
        main(["raw.csv", "--processed", "processed.csv", "--metrics", "out/metrics.json"])
        yield {
            "uri": f"sqlite:///{folder}/mlflow.db",
            "processed": pd.read_csv(folder / "processed.csv", parse_dates=["timestamp"]),
            "result": json.loads((folder / "out/metrics.json").read_text()),
            "seen": seen,
        }


def test_runner_reports_metrics_params_and_versions(pipeline_run):
    result = pipeline_run["result"]
    assert result["promoted"] is True
    assert result["data"]["raw_rows"] == 800
    assert {"rmse", "mae", "r2", "baseline_lag1_rmse", "baseline_current_rmse"} <= set(result["metrics"])
    expected = yaml.safe_load((ROOT / "params.yaml").read_text())["train"]
    for name in ["n_estimators", "max_depth", "learning_rate", "early_stopping_rounds"]:
        assert float(result["params"][name]) == expected[name]
    assert result["params"]["random_state"] == str(expected["seed"])
    assert set(result["versions"]) == {"python", "mlflow", "numpy", "pandas", "scikit-learn", "xgboost"}


def test_early_stopping_never_sees_the_test_period(pipeline_run):
    rows, seen, params = pipeline_run["processed"], pipeline_run["seen"], pipeline_run["result"]["params"]
    test_start = pd.Timestamp(params["test_first_hour"])
    hour = pd.Timedelta(hours=1)
    assert seen["eval_sets"] == 1
    fitted, stopped = rows.loc[seen["train"], "timestamp"], rows.loc[seen["validation"], "timestamp"]
    # Kể cả giờ của target (t+1) cũng phải nằm trước phần kế tiếp
    assert fitted.max() + hour < stopped.min()
    assert stopped.max() + hour < test_start
    assert int(params["test_rows"]) == (rows["timestamp"] >= test_start).sum()


def test_baselines_use_the_same_test_rows(pipeline_run):
    result, rows = pipeline_run["result"], pipeline_run["processed"]
    test = rows[rows["timestamp"] >= pd.Timestamp(result["params"]["test_first_hour"])]
    target = test["target_pm25_next_1h"]
    assert result["metrics"]["baseline_lag1_rmse"] == pytest.approx(root_mean_squared_error(target, test["pm25_lag_1h"]))
    assert result["metrics"]["baseline_current_rmse"] == pytest.approx(root_mean_squared_error(target, test["PM2.5"]))


def test_api_serves_the_promoted_model(pipeline_run, monkeypatch):
    """Đường đi thật: model đã train -> Registry -> lifespan của API -> /health và /predict (không mock)."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", pipeline_run["uri"])
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok", "model_loaded": True, "model_version": "1"}
        response = client.post("/predict", json=valid_input)
    assert response.status_code == 200, response.text
    assert response.json()["model_version_used"] == "1"
    assert 0 < response.json()["pm25_prediction"] < 100


def test_api_starts_without_a_production_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/empty.db")
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok", "model_loaded": False, "model_version": None}
        assert client.post("/predict", json=valid_input).status_code == 503


def test_split_uses_one_boundary_for_every_station():
    """Trạm 2 chỉ có nửa sau: chia theo dòng sẽ đưa giờ test của trạm này vào train."""
    raw = make_raw(hours=200)
    raw = raw.drop(raw[(raw["Station_No"] == 2)].index[:100])
    rows = create_features(raw).reset_index()
    parts = train.split_by_time(rows, validation_size=0.15, test_size=0.2)
    fitted, stopped, tested = (set(part["timestamp"]) for part in parts)
    assert max(fitted) < min(stopped) and max(stopped) < min(tested)
    assert all(part["Station_No"].nunique() == 2 for part in parts)


def test_split_needs_enough_hours():
    with pytest.raises(ValueError, match="hours"):
        train.split_by_time(create_features(make_raw(hours=6)).reset_index(), 0.15, 0.2)


def test_dvc_stage_commands_train_a_model(tmp_path):
    """Các lệnh trong dvc.yaml phải chạy được như script, và train phải tạo ra một run."""
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]
    (tmp_path / "data/raw").mkdir(parents=True)
    make_raw(hours=100).to_csv(tmp_path / "data/raw/hcmc_aqi.csv", index=False)
    (tmp_path / "src").symlink_to(ROOT / "src")
    (tmp_path / "params.yaml").symlink_to(ROOT / "params.yaml")
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    for stage in ["preprocess", "train"]:
        python, *args = stages[stage]["cmd"].split()
        assert python == "python"
        subprocess.run([sys.executable, *args], cwd=tmp_path, check=True, env=os.environ | {"MLFLOW_TRACKING_URI": uri})
    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name(train.EXPERIMENT_NAME)
    assert len(client.search_runs([experiment.experiment_id])) == 1
    assert client.search_registered_models(f"name='{MODEL_NAME}'") == []
