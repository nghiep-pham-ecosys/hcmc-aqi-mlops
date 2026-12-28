import numpy as np
import pandas as pd
import pytest

from src.api.schemas import AQIInputFeature
from src.pipeline import preprocess, train
from src.pipeline.preprocess import create_features, parse_timestamps, run_preprocessing

from .conftest import make_raw

# Mỗi cột có một mốc riêng, nên một giá trị cũng cho biết nó thuộc cột nào
OFFSETS = {"PM2.5": 0, "CO": 10_000, "NO2": 20_000, "O3": 30_000, "Temperature": 40_000, "Humidity": 50_000}


def ramp(hours, stations=2):
    """Giá trị = mốc của cột + 1000 * trạm + số giờ từ mốc đầu: mỗi giá trị cho biết cột, trạm và giờ của nó."""
    raw = make_raw(hours=hours, stations=stations)
    elapsed = (parse_timestamps(raw["date"]) - pd.Timestamp("2021-02-01")) / pd.Timedelta(hours=1)
    for column, offset in OFFSETS.items():
        raw[column] = offset + 1000.0 * raw["Station_No"] + elapsed
    return raw


def assert_clock_is_right(out):
    """Mọi lag, trung bình và target phải đúng trạm và đúng giờ."""
    now = 1000.0 * out["Station_No"] + (out.index - pd.Timestamp("2021-02-01")) / pd.Timedelta(hours=1)
    np.testing.assert_allclose(out["PM2.5"], now)
    np.testing.assert_allclose(out["pm25_lag_1h"], now - 1)
    np.testing.assert_allclose(out["pm25_rolling_3h_mean"], now - 2)
    np.testing.assert_allclose(out["target_pm25_next_1h"], now + 1)
    np.testing.assert_allclose(out["co_lag_1h"], OFFSETS["CO"] + now - 1)
    np.testing.assert_allclose(out["no2_lag_1h"], OFFSETS["NO2"] + now - 1)
    np.testing.assert_allclose(out["o3_lag_1h"], OFFSETS["O3"] + now - 1)
    np.testing.assert_allclose(out["temperature"], OFFSETS["Temperature"] + now)
    np.testing.assert_allclose(out["humidity"], OFFSETS["Humidity"] + now)
    assert out["hour_of_day"].tolist() == [t.hour for t in out.index]
    assert out["day_of_week"].tolist() == [t.weekday() for t in out.index]
    assert out["month_of_year"].tolist() == [t.month for t in out.index]


def test_output_has_every_api_feature():
    out = create_features(make_raw(hours=10))
    assert set(AQIInputFeature.model_fields) <= set(out.columns)


def test_feature_lists_match_the_api_schema():
    assert preprocess.FEATURES == train.FEATURES == list(AQIInputFeature.model_fields)
    assert preprocess.TARGET == train.TARGET


def test_stations_are_not_mixed():
    out = create_features(ramp(hours=10))
    # 10 giờ: bỏ 3 giờ đầu (rolling) và giờ cuối (target)
    assert out.groupby("Station_No").size().to_dict() == {1: 6, 2: 6}
    assert_clock_is_right(out)


def test_no_lag_or_target_crosses_a_gap():
    raw = ramp(hours=24)
    hour = parse_timestamps(raw["date"]).dt.hour
    raw = raw[~((raw["Station_No"] == 1) & (hour == 10))] # chỉ trạm 1 thiếu giờ thứ 10

    out = create_features(raw)

    assert_clock_is_right(out)
    kept = {station: sorted(rows.index.hour) for station, rows in out.groupby("Station_No")}
    # The missing hour 10 is in the window t-3..t+1 of the hours 9 to 13
    assert kept == {1: [3, 4, 5, 6, 7, 8, *range(14, 23)], 2: list(range(3, 23))}


def test_empty_cell_is_a_gap_too():
    raw = ramp(hours=24, stations=1)
    raw.loc[10, "PM2.5"] = np.nan
    out = create_features(raw)
    assert_clock_is_right(out)
    assert set(range(9, 14)).isdisjoint(out.index.hour)


def test_two_rows_in_the_same_hour_become_their_mean():
    raw = ramp(hours=10, stations=1)
    extra = raw.iloc[[5]].assign(**{"date": "01-02-2021 05:30", "PM2.5": raw.loc[5, "PM2.5"] + 10})
    out = create_features(pd.concat([raw, extra]))
    # Giờ 5 có hai số đo, 1005 và 1015
    assert out.loc["2021-02-01 05:00", "PM2.5"] == 1010
    assert out.loc["2021-02-01 06:00", "pm25_lag_1h"] == 1010


def test_row_order_does_not_matter():
    raw = ramp(hours=24)
    pd.testing.assert_frame_equal(
        create_features(raw), create_features(raw.sample(frac=1, random_state=0)))


@pytest.mark.parametrize("text", ["03-02-2021 21:00", "2021-02-03 21:00:00", "03/02/2021 21:00", "03/02/2021 21:00:00"])
def test_third_of_february_is_not_second_of_march(text):
    assert parse_timestamps(pd.Series([text]))[0] == pd.Timestamp(2021, 2, 3, 21)


def test_unknown_date_format_is_an_error():
    with pytest.raises(ValueError, match="date"):
        parse_timestamps(pd.Series(["02/23/2021 21:00"]))


def test_missing_station_column_is_an_error():
    with pytest.raises(ValueError, match="Station_No"):
        create_features(make_raw(hours=10).drop(columns="Station_No"))


def test_run_preprocessing_writes_the_file_and_reports_counts(tmp_path):
    make_raw(hours=10).to_csv(tmp_path / "raw.csv", index=False)
    stats = run_preprocessing(str(tmp_path / "raw.csv"), str(tmp_path / "out" / "processed.csv"))
    assert stats == {
        "raw_rows": 20, "raw_first_timestamp": "2021-02-01 00:00:00", "raw_last_timestamp": "2021-02-01 09:00:00",
        "stations": 2, "processed_rows": 12,
    }
    assert len(pd.read_csv(tmp_path / "out" / "processed.csv")) == 12
