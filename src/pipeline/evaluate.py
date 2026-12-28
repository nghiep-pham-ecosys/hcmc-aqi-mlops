import math

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient


def _get_metric(client: MlflowClient, run_id: str, metric: str) -> float:
    """Đọc metric của một run. Báo lỗi nếu metric bị thiếu, NaN hoặc vô cực."""
    metrics = client.get_run(run_id).data.metrics
    if metric not in metrics:
        raise ValueError(f"Run {run_id} không có metric '{metric}' (chỉ có: {sorted(metrics)})")
    value = metrics[metric]
    if not math.isfinite(value):
        raise ValueError(f"Metric '{metric}' của run {run_id} không hợp lệ: {value}")
    return value


def compare_and_promote_model(
    mlflow_tracking_uri: str,
    model_name: str,
    new_run_id: str,
    comparison_metric: str = "rmse",
    lower_is_better: bool = True
) -> bool:
    """
    So sánh mô hình mới (từ new_run_id) với mô hình "Production" hiện tại.
    Promote (thăng hạng) mô hình mới nếu nó tốt hơn, hoặc nếu chưa có mô hình "Production".

    Mọi lỗi khác (server không phản hồi, metric thiếu hoặc NaN) được raise để task Airflow
    báo failed; khi đó không có gì được promote.
    """
    client = MlflowClient(tracking_uri=mlflow_tracking_uri)

    # 1. Lấy metric của mô hình mới
    new_metric = _get_metric(client, new_run_id, comparison_metric)

    # 2. Lấy metric của mô hình "Production" hiện tại
    # Chỉ bắt lỗi "model chưa tồn tại" của đúng lệnh này; các lỗi khác phải được nhìn thấy
    try:
        prod_versions = client.get_latest_versions(model_name, stages=["Production"])
    except MlflowException as e:
        if e.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        client.create_registered_model(model_name)
        prod_versions = []

    if prod_versions:
        current_metric = _get_metric(client, prod_versions[0].run_id, comparison_metric)
    else:
        print("Không có mô hình 'Production' nào. Tự động promote mô hình đầu tiên.")
        current_metric = float('inf') if lower_is_better else float('-inf')

    print(f"So sánh mô hình: Mới ({comparison_metric}={new_metric:.4f}) vs. Production ({comparison_metric}={current_metric:.4f})")

    # 3. Logic so sánh
    is_better = (new_metric < current_metric) if lower_is_better else (new_metric > current_metric)
    
    if is_better:
        print("Mô hình mới tốt hơn. Đang đăng ký và promote...")
        
        # 1. Đăng ký (register) mô hình mới từ run
        model_uri = f"runs:/{new_run_id}/model"
        # MLflow 3 lưu model ngoài artifact của run. register_model tìm đúng model đã log và báo lỗi nếu
        # run không có model; create_model_version sẽ đăng ký một đường dẫn rỗng.
        # register_model chỉ dùng tracking URI toàn cục
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        model_version = mlflow.register_model(model_uri, model_name)
        
        # 2. Thêm mô tả
        client.update_model_version(
            name=model_name,
            version=model_version.version,
            description=f"Auto-promoted by Airflow. Metric ({comparison_metric}): {new_metric:.4f}"
        )
        
        # 3. Chuyển sang "Production" (và lưu trữ version cũ)
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="Production",
            archive_existing_versions=True
        )
        print(f"Promoted Version {model_version.version} lên 'Production'.")
        return True
    else:
        print("Mô hình mới không tốt hơn. Không promote.")
        # Xóa version vừa đăng ký (nếu muốn)
        return False
