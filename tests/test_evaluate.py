import functools
import shutil
import warnings

import mlflow
import numpy as np
import pytest
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from xgboost import XGBRegressor

from src.pipeline.evaluate import compare_and_promote_model

MODEL = "test-model"


class Store:
    """MLflow thật trên SQLite trong thư mục tạm (không mock)."""

    def __init__(self, folder):
        self.uri = f"sqlite:///{folder}/mlflow.db"
        self.client = MlflowClient(tracking_uri=self.uri)
        self.experiment_id = self.client.create_experiment("exp", artifact_location=(folder / "artifacts").as_uri())

    def run(self, log_model=True, **metrics):
        """Một run có metrics và một model thật: MLflow 3 chỉ đăng ký được model đã log."""
        mlflow.set_tracking_uri(self.uri)
        with mlflow.start_run(experiment_id=self.experiment_id) as run:
            if log_model:
                mlflow.xgboost.log_model(tiny_model(), name="model", pip_requirements=["xgboost"])
        run_id = run.info.run_id
        for name, value in metrics.items():
            self.client.log_metric(run_id, name, value)
        return run_id

    def promote(self, run_id, **kwargs):
        return compare_and_promote_model(self.uri, MODEL, run_id, **kwargs)

    def set_production(self, run_id):
        """Đưa run lên Production mà không dùng code đang được test."""
        self.client.create_registered_model(MODEL)
        version = self.client.create_model_version(MODEL, f"runs:/{run_id}/model", run_id).version
        self.client.transition_model_version_stage(MODEL, version, "Production")

    def versions(self):
        """{run_id: stage} của mọi version đã đăng ký."""
        return {v.run_id: v.current_stage for v in self.client.search_model_versions(f"name='{MODEL}'")}


@functools.cache
def tiny_model():
    return XGBRegressor(n_estimators=1, max_depth=1).fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))


@pytest.fixture(scope="module")
def empty_db(tmp_path_factory):
    """Tạo schema MLflow một lần (khoảng 5 giây); mỗi test dùng một bản sao."""
    folder = tmp_path_factory.mktemp("empty_db")
    MlflowClient(tracking_uri=f"sqlite:///{folder}/mlflow.db").search_experiments()
    return folder / "mlflow.db"


@pytest.fixture
def store(tmp_path, empty_db):
    shutil.copy(empty_db, tmp_path / "mlflow.db")
    with warnings.catch_warnings():
        # MLflow đánh dấu stages là deprecated, nhưng vẫn hỗ trợ
        warnings.simplefilter("ignore", FutureWarning)
        yield Store(tmp_path)


def test_missing_registered_model_promotes_first_model(store):
    new = store.run(rmse=10.0)
    assert store.promote(new) is True
    assert store.versions() == {new: "Production"}


def test_registered_model_without_production_version_promotes(store):
    store.client.create_registered_model(MODEL)
    new = store.run(rmse=10.0)
    assert store.promote(new) is True
    assert store.versions() == {new: "Production"}


@pytest.mark.parametrize(
    ("metric", "lower_is_better", "old_value", "new_value", "promoted"),
    [
        ("rmse", True, 10.0, 9.0, True),
        ("rmse", True, 10.0, 10.0, False),
        ("rmse", True, 10.0, 11.0, False),
        ("r2", False, 0.8, 0.9, True),
        ("r2", False, 0.8, 0.8, False),
        ("r2", False, 0.8, 0.7, False),
    ],
)
def test_compares_with_production(store, metric, lower_is_better, old_value, new_value, promoted):
    old = store.run(**{metric: old_value})
    store.set_production(old)
    new = store.run(**{metric: new_value})

    assert store.promote(new, comparison_metric=metric, lower_is_better=lower_is_better) is promoted

    expected = {old: "Archived", new: "Production"} if promoted else {old: "Production"}
    assert store.versions() == expected


@pytest.mark.parametrize("bad_metrics", [{}, {"rmse": float("nan")}])
def test_bad_metric_on_new_run_is_an_error(store, bad_metrics):
    old = store.run(rmse=10.0)
    store.set_production(old)
    with pytest.raises(ValueError, match="rmse"):
        store.promote(store.run(**bad_metrics))
    assert store.versions() == {old: "Production"}


def test_nan_first_model_is_not_promoted(store):
    with pytest.raises(ValueError, match="rmse"):
        store.promote(store.run(rmse=float("nan")))
    assert store.versions() == {}


@pytest.mark.parametrize("bad_metrics", [{}, {"rmse": float("nan")}])
def test_bad_metric_on_production_run_is_an_error(store, bad_metrics):
    old = store.run(**bad_metrics)
    store.set_production(old)
    with pytest.raises(ValueError, match="rmse"):
        store.promote(store.run(rmse=1.0))
    assert store.versions() == {old: "Production"}


def test_wrong_metric_name_is_an_error(store):
    old = store.run(rmse=10.0)
    store.set_production(old)
    with pytest.raises(ValueError, match="rmsee"):
        store.promote(store.run(rmse=1.0), comparison_metric="rmsee")
    assert store.versions() == {old: "Production"}


def test_registry_error_is_raised_and_nothing_is_promoted(store, monkeypatch):
    """Registry lỗi sau khi đã đọc được run mới: không được coi là 'mô hình đầu tiên'."""
    old = store.run(rmse=10.0)
    store.set_production(old)
    new = store.run(rmse=1.0)

    def server_error(*args, **kwargs):
        raise MlflowException("registry down")

    monkeypatch.setattr(MlflowClient, "get_latest_versions", server_error)
    with pytest.raises(MlflowException, match="registry down"):
        store.promote(new)
    assert store.versions() == {old: "Production"}


def test_deleted_production_run_is_an_error(store, monkeypatch):
    """RESOURCE_DOES_NOT_EXIST từ get_run không có nghĩa là 'chưa có mô hình'."""
    old = store.run(rmse=10.0)
    store.set_production(old)
    new = store.run(rmse=1.0)
    real_get_run = MlflowClient.get_run

    def get_run(self, run_id):
        return real_get_run(self, "0" * 32 if run_id == old else run_id)

    monkeypatch.setattr(MlflowClient, "get_run", get_run)
    with pytest.raises(MlflowException) as error:
        store.promote(new)
    assert error.value.error_code == "RESOURCE_DOES_NOT_EXIST"
    assert store.versions() == {old: "Production"}


def test_unreachable_server_is_an_error(monkeypatch):
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    with pytest.raises(MlflowException):
        compare_and_promote_model("http://127.0.0.1:9", MODEL, "0" * 32)


def test_promoted_version_can_be_loaded(store):
    """Version trên Production phải trỏ tới một model thật, không phải một đường dẫn rỗng."""
    store.promote(store.run(rmse=10.0))
    mlflow.set_tracking_uri(store.uri)
    model = mlflow.pyfunc.load_model(f"models:/{MODEL}/Production")
    assert model.predict(np.array([[0.0]])).shape == (1,)


def test_promotion_uses_the_given_uri_and_not_the_global_one(store, tmp_path):
    new = store.run(rmse=10.0)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/other.db")
    assert store.promote(new) is True
    assert store.versions() == {new: "Production"}


def test_run_without_a_logged_model_is_an_error(store):
    old = store.run(rmse=10.0)
    store.set_production(old)
    with pytest.raises(MlflowException, match="logged_model"):
        store.promote(store.run(log_model=False, rmse=1.0))
    assert store.versions() == {old: "Production"}
