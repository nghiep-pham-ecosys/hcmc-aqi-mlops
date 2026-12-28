import os

import pandas as pd

RAW_DATA_PATH = "data/raw/hcmc_aqi.csv"
PROCESSED_DATA_PATH = "data/processed/processed_aqi.csv"

DATE_COLUMN = "date"
STATION_COLUMN = "Station_No"
POLLUTANTS = ['PM2.5', 'CO', 'NO2', 'O3']

# Tên cột trong file thô -> tên trong `AQIInputFeature` (src/api/schemas.py)
WEATHER_COLUMNS = {'Temperature': 'temperature', 'Humidity': 'humidity'}
WEATHER = list(WEATHER_COLUMNS.values())

# Các features PHẢI khớp với `AQIInputFeature` trong schemas.py
FEATURES = [
    'temperature', 'humidity', 'co_lag_1h', 'no2_lag_1h', 'o3_lag_1h',
    'pm25_lag_1h', 'pm25_rolling_3h_mean', 'hour_of_day',
    'day_of_week', 'month_of_year'
]
TARGET = 'target_pm25_next_1h'

# Never guess the date format: with dayfirst=True pandas reads the ISO date 2021-02-03 as 2 March.
DATE_FORMATS = ["%d-%m-%Y %H:%M", "ISO8601", "%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S"]


def parse_timestamps(values: pd.Series) -> pd.Series:
    """Đọc cột ngày giờ theo đúng một định dạng cho cả cột (ngày-tháng-năm như file thô, hoặc ISO)."""
    for date_format in DATE_FORMATS:
        try:
            return pd.to_datetime(values, format=date_format)
        except ValueError:
            continue
    raise ValueError(f"Cannot read the '{DATE_COLUMN}' column with any of {DATE_FORMATS}")


def _to_hourly(station_rows: pd.DataFrame) -> pd.DataFrame:
    """Một dòng cho mỗi giờ của một trạm; giờ bị thiếu thành một dòng NaN."""
    hourly = station_rows.groupby(level='timestamp').mean()
    return hourly.asfreq('h')


def create_features(df):
    """
    Tạo các đặc trưng time-series cho từng trạm.

    A row at hour t uses the weather and the calendar of t, pollutants of t-1 and the PM2.5 mean of t-3..t-1.
    The target is PM2.5 at t+1. A row is kept only when its station has every hour from t-3 to t+1, so no lag,
    rolling mean or target crosses a station or a gap.
    """
    df_in = df.rename(columns=WEATHER_COLUMNS)
    value_columns = POLLUTANTS + WEATHER
    missing = [c for c in [DATE_COLUMN, STATION_COLUMN, *value_columns] if c not in df_in.columns]
    if missing:
        raise ValueError(f"Raw data has no column {missing} (found: {df.columns.tolist()})")

    # Chuyển đổi thời gian
    df_in['timestamp'] = parse_timestamps(df_in[DATE_COLUMN]).dt.floor('h')
    df_in = df_in.set_index('timestamp')

    stations = []
    for station, station_rows in df_in.groupby(STATION_COLUMN):
        df_out = _to_hourly(station_rows[value_columns])
        df_out.insert(0, STATION_COLUMN, station)

        # Tạo đặc trưng từ thời gian
        df_out['hour_of_day'] = df_out.index.hour
        df_out['day_of_week'] = df_out.index.day_of_week
        df_out['month_of_year'] = df_out.index.month

        # Tạo đặc trưng trễ (Lag Features). Mỗi dòng là một giờ, nên shift(1) là đúng 1 giờ
        for col in value_columns:
            # Giữ tên nhất quán (ví dụ: 'pm2.5' -> 'pm25_lag_1h')
            col_name_lower = col.lower().replace('.', '')
            df_out[f'{col_name_lower}_lag_1h'] = df_out[col].shift(1)

        # Tạo đặc trưng trượt (Rolling Features)
        df_out['pm25_rolling_3h_mean'] = df_out['PM2.5'].shift(1).rolling(window=3).mean()

        # Tạo biến mục tiêu: PM2.5 của giờ kế tiếp (t+1)
        df_out[TARGET] = df_out['PM2.5'].shift(-1)
        stations.append(df_out)

    df_out = pd.concat(stations)

    # Xóa các dòng NaN (do lag/rolling/target). PM2.5 at t is not a feature, but a baseline needs it on the same rows
    df_out = df_out.dropna(subset=[*FEATURES, 'PM2.5', TARGET])

    return df_out.sort_values(['timestamp', STATION_COLUMN])

def run_preprocessing(raw_path: str = RAW_DATA_PATH, processed_path: str = PROCESSED_DATA_PATH) -> dict:
    """Chạy toàn bộ pipeline tiền xử lý. Trả về số dòng và khoảng thời gian của dữ liệu."""
    print("Loading raw data...")
    # Tải dữ liệu thô (từ Mendeley )
    df_raw = pd.read_csv(raw_path)

    # (Tùy chọn) Thêm dòng này để kiểm tra tên các cột trong file CSV của bạn
    print("Columns in the raw data:", df_raw.columns.tolist())

    print("Creating features...")
    df_processed = create_features(df_raw)

    print(f"Saving processed data to {processed_path}")
    os.makedirs(os.path.dirname(os.path.abspath(processed_path)), exist_ok=True)
    df_processed.to_csv(processed_path)
    print("Preprocessing finished.")

    timestamps = parse_timestamps(df_raw[DATE_COLUMN])
    return {
        "raw_rows": len(df_raw),
        "raw_first_timestamp": str(timestamps.min()),
        "raw_last_timestamp": str(timestamps.max()),
        "stations": int(df_raw[STATION_COLUMN].nunique()),
        "processed_rows": len(df_processed),
    }

if __name__ == "__main__":
    run_preprocessing()
