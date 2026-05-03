from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.forecast.forecasting import (  # noqa: E402
    build_daily_demand_series,
    fit_arima,
    save_pickle,
    try_fit_prophet,
)
from src.models.training import train_all  # noqa: E402


def main() -> None:
    raw_dir = ROOT / "data" / "raw"
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    metrics = train_all(raw_dir=raw_dir, models_dir=models_dir)

    sales = pd.read_csv(raw_dir / "sales.csv", parse_dates=["date"])
    daily = build_daily_demand_series(sales)

    arima_res = fit_arima(daily)
    save_pickle(arima_res, models_dir / "arima_model.pkl")

    prophet_model = try_fit_prophet(daily)
    if prophet_model is not None:
        save_pickle(prophet_model, models_dir / "prophet_model.pkl")
        has_prophet = True
    else:
        has_prophet = False

    print("Training complete.")
    print("Saved:")
    print(f"- {models_dir / 'rf_price_pipeline.joblib'}")
    print(f"- {models_dir / 'rf_reco_pipeline.joblib'}")
    print(f"- {models_dir / 'arima_model.pkl'}")
    if has_prophet:
        print(f"- {models_dir / 'prophet_model.pkl'}")
    else:
        print("- prophet not installed; skipped prophet model export")

    print("\nMetrics:")
    print(metrics)


if __name__ == "__main__":
    main()

