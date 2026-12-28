# HCMC air quality forecasting: an MLOps learning project

A learning project that wires common MLOps tools around one model: an XGBoost regressor that predicts the next hour's
PM2.5 at monitoring stations in Ho Chi Minh City. Airflow retrains it, MLflow tracks and promotes it, FastAPI serves
it, and Prometheus and Grafana watch the API.

This README describes what the code in this repository does.

## Results

One run on 2026-12-28, on the public HelthyAir dataset ([data credit](#data-credit)). The test period is the last 20%
of the hours; training and early stopping never saw it. RMSE and MAE are in µg/m³.

| On the same 5,285 test rows | RMSE | MAE | R² |
|---|---|---|---|
| XGBoost model (newest PM2.5 it sees: t-1) | 9.43 | 5.47 | 0.435 |
| Persistence, PM2.5 at t-1 | 10.77 | 5.39 | 0.261 |
| Persistence, PM2.5 at t (one hour newer than the model sees) | 8.78 | 3.63 | 0.510 |

**Does the model beat the baseline? Only partly.** Against the last PM2.5 value it may see, its RMSE is 12.5% lower,
but most of that gain comes from 6 of the 5,285 test rows, around two one-hour spikes; without those rows it is 4.7%.
Its MAE is 1.6% higher, so it is no better on a typical hour. It loses on every metric to simply repeating the current
PM2.5 value. If you have the current reading, that is the better forecast. Nothing was
tuned after the test numbers were seen.

| | |
|---|---|
| Raw data | 52,548 rows, 6 stations, 2021-02-23 21:00 to 2022-06-21 17:00 |
| Rows after cleaning | 31,520 (60%); the others have an empty input or a gap between t-3 and t+1 |
| Train | 22,058 rows, 2021-02-24 00:00 to 2022-01-10 01:00 |
| Validation | 4,171 rows, 2022-01-10 03:00 to 2022-03-17 07:00 |
| Test | 5,285 rows, 2022-03-17 09:00 to 2022-06-21 16:00 |
| Code | commit `cb34465` (branch `feat/5-training-run`, before the squash merge) |
| Seed and parameters | seed 42 and the values in `params.yaml`; early stopping kept 49 trees |
| Versions | Python 3.11.18, mlflow 3.19.0, xgboost 3.2.0, scikit-learn 1.9.1, pandas 3.1.2, numpy 2.4.6 |

Limits of this result:

- The RMSE gain depends on two spikes at station 6: 230 on 2022-05-02 10:00 and 266 on 2022-06-02 20:00, while the
  three hours before and after each read between 7 and 24. Six test rows have a spike as their target, their current
  value or their t-1 value. Without them the RMSE is 8.23 for the model, 8.63 for persistence at t-1 and 6.01 for
  persistence at t, so the gain over t-1 is 4.7% instead of 12.5%, and the MAE is 3.1% higher (5.38 against 5.22). The
  table above keeps all rows.
- It is one split and one season. The test period runs from March to June, and training holds less than one full year.
- Validation and test rows come from stations 3, 4 and 6 only. Stations 1, 2 and 5 have complete rows in the training
  period only (4,762 of the 22,058 training rows), so nothing here says how well the model works for them.
- The sensor values are used as they are. At station 4, 82% of the humidity values in the file, and all of them in its
  1,868 test rows, are below 20%, which is not plausible for this city; 207 PM2.5 values in the file are exactly 0.
- The file has no units; the dataset page gives µg/m³ for the pollutants. The median CO is about 790, while the example
  request in `src/api/schemas.py` uses 0.5.

## What is in the repository

| Part | Files | What it does |
|---|---|---|
| Data pipeline | `dvc.yaml`, `src/pipeline/preprocess.py` | Builds lag and rolling features per station from `data/raw/hcmc_aqi.csv` into `data/processed/processed_aqi.csv`. A row is kept only if its station has every hour from t-3 to t+1, so nothing crosses a station or a gap. |
| Training | `src/pipeline/train.py`, `params.yaml` | Trains an XGBoost regressor (up to 150 trees, depth 8, learning rate 0.05, fixed seed) on 10 features. Splits the hours in time order into 65% train, 15% validation and 20% test, with the same boundaries for all stations. Early stopping sees validation only. Logs the parameters, the model, and RMSE, MAE and R² for the model and two persistence baselines to MLflow. |
| Local runner | `src/pipeline/run_local.py` | Preprocesses, trains, evaluates and promotes once, without Airflow, Docker or DVC, and writes `metrics.json`. |
| Promotion | `src/pipeline/evaluate.py` | Compares the new run's RMSE with the model in the MLflow `Production` stage and promotes the new one if it is lower, or if there is no `Production` model yet. Any other error (server down, missing or NaN metric) fails the task and promotes nothing. |
| Orchestration | `dags/aqi_retraining_dag.py` | Daily Airflow DAG `hcmc_aqi_retraining_pipeline`: check for new data (simulated, always true), `dvc pull`, train, evaluate and promote the model `hcmc-aqi-predictor`. |
| Serving | `src/api/`, `Dockerfile` | FastAPI app with `GET /health` and `POST /predict`. It loads `models:/hcmc-aqi-predictor/Production` from MLflow at start-up and exposes Prometheus metrics at `/metrics`. |
| Monitoring | `monitoring/` | Prometheus (port 9090) scrapes the API at `host.docker.internal:8000/metrics`; Grafana (port 3000) has a FastAPI dashboard file and an admin/admin login. |
| Airflow stack | `docker-compose.yaml`, `Dockerfile.airflow`, `config/airflow.cfg` | Airflow with the Celery executor, PostgreSQL and Redis; UI on port 8080, Flower on port 5555. |
| Tests | `tests/` | Feature tests with two stations and a gap, promotion tests against a temporary SQLite MLflow store, API tests with a mocked model, and one full run on synthetic data that ends in `/health` and `/predict` with the promoted model. |
| CI/CD | `.github/workflows/` | On pull requests: Ruff and pytest. On pushes to `main`: build and push the API image to Docker Hub, then deploy it to Google Cloud Run (needs repository secrets). |

The model features are `temperature`, `humidity`, `co_lag_1h`, `no2_lag_1h`, `o3_lag_1h`, `pm25_lag_1h`,
`pm25_rolling_3h_mean`, `hour_of_day`, `day_of_week` and `month_of_year` (`src/api/schemas.py`).

## Forecast horizon

For a row at hour t:

- **Target:** PM2.5 at t+1.
- **Weather and calendar features:** temperature, humidity, hour, weekday and month of hour t.
- **Pollutant features:** values of t-1, and the PM2.5 mean of t-3 to t-1. PM2.5 at t is not a feature.

So the forecast is one hour ahead of the weather reading, but **two hours ahead of the newest PM2.5 value that the
model sees**. Adding PM2.5 at t would shorten that to one hour, but it would change the `/predict` request, so the
request stays as it is.

The model is therefore compared with two persistence baselines on the same test rows:

- `baseline_lag1`: PM2.5 at t-1, the newest value the model may see. This is the fair comparison.
- `baseline_current`: PM2.5 at t, one hour newer than anything the model sees. It shows what the missing hour is worth.

## Run the pipeline once on your machine

You need Python 3.11, and no Docker, Airflow, DVC or cloud account.

1. **Install.** From the repository root:

   ```bash
   python3.11 -m venv .venv
   .venv/bin/pip install pandas "scikit-learn>=1.4" xgboost pyyaml "mlflow>=3.0"
   ```

2. **Get the data by hand.** Scripted downloads get a 403, so this is a manual step. Open <https://doi.org/10.17632/pk6tzrjks8.1> in a browser, download
   `Air Quality Ho Chi Minh City.csv` and save it as `data/raw/hcmc_aqi.csv`. Git ignores that folder. The file that
   `dvc.lock` records has 4,763,898 bytes; `md5sum data/raw/hcmc_aqi.csv` must print
   `a318c7052ddd607da0db2aadced773d1`.
3. **Run.**

   ```bash
   .venv/bin/python -m src.pipeline.run_local data/raw/hcmc_aqi.csv
   ```

The run writes `metrics.json`: metrics of the model and the baselines, parameters, row counts, the first and last hour
of each split, commit, MD5 of the data and library versions. The model goes to `mlflow.db` and `mlruns/`. Git ignores
all three. The seed is fixed in `params.yaml`. A second run in the same folder reports `"promoted": false`, because an
equal RMSE is not better; delete `mlflow.db` and `mlruns/` to start again.

`dvc repro` runs the same preprocessing and training from `dvc.yaml`, but does not promote the model. Without
`MLFLOW_TRACKING_URI` it logs to `sqlite:///mlflow.db`.

## Data credit

Rajnish Rakholia, Quan Le, Bang Ho, Khue Vu and Ricardo Simon (2022): The HelthyAir Dataset: Outdoor Air Quality in
Ho Chi Minh City, Vietnam. Mendeley Data, version 1, DOI [10.17632/pk6tzrjks8.1](https://doi.org/10.17632/pk6tzrjks8.1),
licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data is not part of this repository.

## Run the full stack

You need Docker with Compose, about 4 GB of RAM for Docker, and Python 3.11 for the tests.

1. **Data.** Download the raw file by hand, as described above, and run `python src/pipeline/preprocess.py`. The DVC
   remote is a private Google Drive folder.
2. **Settings.** `docker-compose.yaml` reads a `.env` file in the project folder. The file is not in the repository
   (`.gitignore` excludes it). Create it with these variables and change the password:

   ```bash
   AIRFLOW_UID=50000                      # run `id -u` and use your user ID
   AIRFLOW_PROJ_DIR=.
   _AIRFLOW_WWW_USER_USERNAME=airflow
   _AIRFLOW_WWW_USER_PASSWORD=change-me
   _PIP_ADDITIONAL_REQUIREMENTS=
   MLFLOW_TRACKING_URI=http://host.docker.internal:5000
   AIRFLOW__WEBSERVER__SECRET_KEY=replace-with-a-generated-key
   ```

   `AIRFLOW__WEBSERVER__SECRET_KEY` must have a value: an empty one overrides the setting in `config/airflow.cfg` with
   an empty key. Generate your own with `python -c "import secrets; print(secrets.token_hex(32))"` and never commit it.

   `config/airflow.cfg` holds only a placeholder for the webserver secret key; the variable above overrides it.

3. **MLflow.** No MLflow server is defined in the compose files. Start one on the host and name the hosts that may call it:

   ```bash
   MLFLOW_SERVER_ALLOWED_HOSTS="host.docker.internal:5000,localhost:5000" mlflow server --host 0.0.0.0 --port 5000
   ```

   Without the variable, MLflow 3.19 answers the containers with 403 "Invalid Host header". The list replaces the
   default one and is matched with the port, so `localhost` alone is not enough.
4. **Airflow.** `docker compose up -d --build`, then open `http://localhost:8080`. The DAG
   `hcmc_aqi_retraining_pipeline` does not load in this stack yet (see [Known gaps](#known-gaps)).
5. **API.** `docker build -t hcmc-aqi-api . && docker run -p 8000:80 -e MODULE_NAME=src.api.main -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 hcmc-aqi-api`,
   then open `http://localhost:8000/docs`. `/predict` returns 503 until a model is in the `Production` stage.
6. **Monitoring.** `docker compose -f monitoring/docker-compose.monitoring.yaml up -d`, then open Grafana at
   `http://localhost:3000`.

Tests: `pip install -r requirements.txt && pytest tests/`.

## Known gaps

- `docker-compose.yaml` follows the Airflow 3.1 template, while `Dockerfile.airflow` builds Airflow 2.8.1. Check
  that the two match before you rely on the stack.
- The DAG cannot run in the Airflow containers. `docker-compose.yaml` mounts only `dags/`, `logs/`, `config/` and
  `plugins/`, and `Dockerfile.airflow` copies only `requirements.txt`, so `src/`, `params.yaml` and the DVC files are
  missing and the DAG already fails on `from src.pipeline...`.
- With those files in place the DAG would still fail: it runs `dvc pull` and then trains without a preprocessing step,
  while `dvc.lock` records the processed file of the old code, with the old column names. That needs `dvc repro` and
  `dvc push` with access to the remote.
- Promotion decides on the test RMSE. Repeated retraining would therefore select models on the test period, and its
  numbers would become too good; a separate period for that decision is missing.
- Promotion compares the RMSE that each run measured on its own test period. When new data moves the test period, the
  two numbers no longer describe the same hours.
- `requirements.txt` sets minimum versions only, so a later install can give slightly different numbers.
- `Dockerfile` does not set `MODULE_NAME`, and its base image looks for `app/main.py` by default, so the image needs
  `MODULE_NAME=src.api.main` (as in step 5); the Cloud Run deploy does not set it either.
- Grafana loads dashboards from `monitoring/grafana/dashboards/`, which does not exist; the dashboard JSON sits in
  `monitoring/grafana/provisioning/dashboards/`, so Grafana starts without it until the file is moved.
- The data check in the DAG is a placeholder, and drift detection (Evidently) is listed in `requirements.txt` but not
  used yet.
- `notebooks/01_exploratory_data_analysis.ipynb` is empty.
