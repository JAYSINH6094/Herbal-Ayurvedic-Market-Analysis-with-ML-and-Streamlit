from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class ForecastInputs:
    ds: pd.Series  # dates
    y: pd.Series  # values


def build_daily_demand_series(sales: pd.DataFrame) -> pd.DataFrame:
    df = sales.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["ds"] = df["date"].dt.floor("D")
    daily = df.groupby("ds", as_index=False)["units_sold"].sum().rename(columns={"units_sold": "y"}).sort_values("ds")
    return daily


def try_fit_prophet(daily: pd.DataFrame):
    try:
        from prophet import Prophet  # type: ignore
    except Exception:
        return None

    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        interval_width=0.80,
    )
    m.fit(daily[["ds", "y"]])
    return m


def fit_arima(daily: pd.DataFrame):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y = daily["y"].astype(float)
    model = SARIMAX(
        y,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = model.fit(disp=False)
    return res


def forecast_with_prophet(model, periods: int, freq: str = "D") -> pd.DataFrame:
    future = model.make_future_dataframe(periods=periods, freq=freq)
    fc = model.predict(future)
    return fc[["ds", "yhat", "yhat_lower", "yhat_upper"]]


def forecast_with_arima(fit_res, start_date: pd.Timestamp, periods: int, freq: str = "D") -> pd.DataFrame:
    pred = fit_res.get_forecast(steps=periods)
    ci = pred.conf_int(alpha=0.20)
    idx = pd.date_range(start_date, periods=periods, freq=freq)
    out = pd.DataFrame(
        {
            "ds": idx,
            "yhat": pred.predicted_mean.values,
            "yhat_lower": ci.iloc[:, 0].values,
            "yhat_upper": ci.iloc[:, 1].values,
        }
    )
    return out


def save_pickle(obj, path: Path) -> None:
    import pickle

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Path):
    import pickle

    with path.open("rb") as f:
        return pickle.load(f)

