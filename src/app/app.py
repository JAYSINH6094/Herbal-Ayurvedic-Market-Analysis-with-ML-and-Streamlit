from __future__ import annotations

from pathlib import Path
import sys

# Ensure project root is importable when Streamlit runs this file directly.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.forecast.forecasting import (
    build_daily_demand_series,
    forecast_with_arima,
    forecast_with_prophet,
    load_pickle,
)


RAW_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"


@st.cache_data
def load_raw() -> dict[str, pd.DataFrame]:
    return {
        "products": pd.read_csv(RAW_DIR / "products.csv"),
        "customers": pd.read_csv(RAW_DIR / "customers.csv"),
        "sales": pd.read_csv(RAW_DIR / "sales.csv", parse_dates=["date"]),
        "recommendations": pd.read_csv(RAW_DIR / "recommendations.csv", parse_dates=["timestamp"]),
    }


def _sorted_unique_safe(series: pd.Series) -> list[str]:
    values = series.dropna().astype(str).unique()
    return sorted(values)


@st.cache_resource
def load_pipelines() -> dict[str, object]:
    return {
        "price": joblib.load(MODELS_DIR / "rf_price_pipeline.joblib"),
        "reco": joblib.load(MODELS_DIR / "rf_reco_pipeline.joblib"),
    }


def _need_files() -> list[Path]:
    required = [
        RAW_DIR / "sales.csv",
        RAW_DIR / "products.csv",
        RAW_DIR / "customers.csv",
        RAW_DIR / "recommendations.csv",
        MODELS_DIR / "rf_price_pipeline.joblib",
        MODELS_DIR / "rf_reco_pipeline.joblib",
        MODELS_DIR / "arima_model.pkl",
    ]
    return [p for p in required if not p.exists()]


def page_home_recommendation(data: dict[str, pd.DataFrame], pipelines: dict[str, object]) -> None:
    st.subheader("Herbal Product Recommendation System")
    st.caption("Personalized recommendation using Random Forest Classifier (synthetic dataset).")

    reco_pipe = pipelines["reco"]
    customers = data["customers"]
    reco = data["recommendations"]

    col1, col2, col3 = st.columns(3)
    with col1:
        skin_type = st.selectbox("Skin Type", sorted(reco["skin_type"].unique().tolist()))
    with col2:
        hair_type = st.selectbox("Hair Type", sorted(reco["hair_type"].unique().tolist()))
    with col3:
        age_group = st.selectbox("Age Group", sorted(customers["age_group"].unique().tolist()))

    gender = st.selectbox("Gender", sorted(customers["gender"].unique().tolist()))
    problem = st.selectbox("Problem", sorted(reco["problem"].unique().tolist()))

    if st.button("Get Recommendation", type="primary"):
        X = pd.DataFrame(
            [
                {
                    "age_group": age_group,
                    "skin_type": skin_type,
                    "hair_type": hair_type,
                    "gender": gender,
                    "problem": problem,
                }
            ]
        )
        pred = reco_pipe.predict(X)[0]
        st.success(f"Recommended Herb: **{pred}**")

        examples = reco[reco["recommended_herb"] == pred].head(8)
        if not examples.empty:
            st.caption("Example historical (synthetic) matches for this herb:")
            st.dataframe(
                examples[["problem", "skin_type", "hair_type", "age_group", "gender", "timestamp"]],
                use_container_width=True,
            )


def page_dashboard(data: dict[str, pd.DataFrame], pipelines: dict[str, object]) -> None:
    st.subheader("Business Intelligence Dashboard")
    st.caption("Sales trends, channel analysis, correlations, and price prediction.")

    sales = data["sales"].copy()
    products = data["products"].copy()

    sales = sales.merge(products[["product_id", "product_name"]], on="product_id", how="left")

    st.markdown("### Sales Trend (Monthly)")
    monthly = (
        sales.assign(month=sales["date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month", as_index=False)["total_selling_price"]
        .sum()
        .sort_values("month")
    )
    fig = px.line(monthly, x="month", y="total_selling_price", markers=True)
    fig.update_layout(yaxis_title="Total Selling Price", xaxis_title="Month")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Sales Channel Comparison")
    ch = sales.groupby("sales_channel", as_index=False)["total_selling_price"].sum().sort_values(
        "total_selling_price", ascending=False
    )
    fig2 = px.bar(ch, x="sales_channel", y="total_selling_price", text_auto=".2s")
    fig2.update_layout(yaxis_title="Total Selling Price", xaxis_title="Sales Channel")
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Correlation Heatmap (Numerical Features)")
    num_cols = ["units_sold", "base_unit_price", "discount_pct", "unit_price", "total_selling_price"]
    corr = sales[num_cols].corr(numeric_only=True)
    heat = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
        )
    )
    heat.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(heat, use_container_width=True)

    st.markdown("### Total Selling Price Prediction (RF Regressor)")
    price_pipe = pipelines["price"]

    c1, c2, c3 = st.columns(3)
    with c1:
        region = st.selectbox("Region", _sorted_unique_safe(sales["region"]))
        sales_channel = st.selectbox("Sales Channel", _sorted_unique_safe(sales["sales_channel"]))
        category = st.selectbox("Category", _sorted_unique_safe(sales["category"]))
    with c2:
        base_unit_price = st.number_input("Base Unit Price", min_value=10.0, max_value=2000.0, value=199.0, step=1.0)
        discount_pct = st.slider("Discount %", min_value=0.0, max_value=45.0, value=10.0, step=1.0) / 100.0
        marketing_scheme = st.selectbox("Marketing Scheme", _sorted_unique_safe(sales["marketing_scheme"]))
    with c3:
        demand_density = st.selectbox("Demand Density", ["Low", "Medium", "High"])
        units_sold = st.number_input("Units Sold", min_value=1, max_value=200, value=5, step=1)
        unit_price = float(np.round(base_unit_price * (1 - discount_pct), 2))
        st.metric("Unit Price (after discount)", f"{unit_price:.2f}")

    if st.button("Predict Total Selling Price"):
        X = pd.DataFrame(
            [
                {
                    "region": region,
                    "sales_channel": sales_channel,
                    "category": category,
                    "base_unit_price": base_unit_price,
                    "discount_pct": discount_pct,
                    "marketing_scheme": marketing_scheme,
                    "demand_density": demand_density,
                    "units_sold": int(units_sold),
                    "unit_price": unit_price,
                }
            ]
        )
        yhat = float(price_pipe.predict(X)[0])
        st.success(f"Predicted Total Selling Price: **{yhat:,.2f}**")


def page_forecasting(data: dict[str, pd.DataFrame]) -> None:
    st.subheader("Demand Forecasting (Prophet vs ARIMA)")
    st.caption("Forecast is built from daily aggregated units sold.")

    sales = data["sales"].copy()
    daily = build_daily_demand_series(sales)

    horizon = st.slider("Forecast horizon (days)", min_value=30, max_value=365, value=90, step=15)

    arima_res = load_pickle(MODELS_DIR / "arima_model.pkl")
    start = pd.to_datetime(daily["ds"].max()) + pd.Timedelta(days=1)
    arima_fc = forecast_with_arima(arima_res, start_date=start, periods=int(horizon))
    arima_fc["model"] = "ARIMA"

    prophet_path = MODELS_DIR / "prophet_model.pkl"
    prophet_fc = None
    if prophet_path.exists():
        try:
            prophet_model = load_pickle(prophet_path)
            prophet_fc = forecast_with_prophet(prophet_model, periods=int(horizon))
            prophet_fc["model"] = "Prophet"
        except Exception:
            prophet_fc = None

    hist = daily.rename(columns={"ds": "date", "y": "value"}).assign(model="History")
    hist["yhat_lower"] = np.nan
    hist["yhat_upper"] = np.nan
    hist = hist.rename(columns={"date": "ds", "value": "yhat"})

    plot_df = pd.concat(
        [
            hist[["ds", "yhat", "yhat_lower", "yhat_upper", "model"]],
            arima_fc[["ds", "yhat", "yhat_lower", "yhat_upper", "model"]],
        ],
        ignore_index=True,
    )
    if prophet_fc is not None:
        plot_df = pd.concat([plot_df, prophet_fc[["ds", "yhat", "yhat_lower", "yhat_upper", "model"]]], ignore_index=True)

    fig = go.Figure()
    for m in plot_df["model"].unique():
        mdf = plot_df[plot_df["model"] == m].sort_values("ds")
        fig.add_trace(go.Scatter(x=mdf["ds"], y=mdf["yhat"], mode="lines", name=m))
        if m in ("ARIMA", "Prophet"):
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([mdf["ds"], mdf["ds"][::-1]]),
                    y=pd.concat([mdf["yhat_upper"], mdf["yhat_lower"][::-1]]),
                    fill="toself",
                    fillcolor="rgba(52, 152, 219, 0.12)" if m == "ARIMA" else "rgba(46, 204, 113, 0.12)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name=f"{m} CI",
                    showlegend=False,
                )
            )
    fig.update_layout(height=520, xaxis_title="Date", yaxis_title="Units Sold (daily)", legend_title="Series")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Forecast Table (ARIMA)")
    st.dataframe(arima_fc.head(30), use_container_width=True)


def page_filtered_data(data: dict[str, pd.DataFrame]) -> None:
    st.subheader("Filtered Data View")
    st.caption("Explore the synthetic dataset by region and product category.")

    sales = data["sales"].copy()
    products = data["products"].copy()
    sales = sales.merge(products[["product_id", "product_name"]], on="product_id", how="left")

    c1, c2 = st.columns(2)
    with c1:
        region = st.multiselect("Region", _sorted_unique_safe(sales["region"]), default=["North", "South"])
    with c2:
        category = st.multiselect("Category", _sorted_unique_safe(sales["category"]), default=["Skincare", "Immunity"])

    filt = sales[sales["region"].isin(region) & sales["category"].isin(category)].copy()

    st.markdown("### Filtered Records")
    st.dataframe(
        filt.sort_values("date", ascending=False).head(500),
        use_container_width=True,
    )

    st.markdown("### Sales Trend (Filtered)")
    trend = (
        filt.assign(month=filt["date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month", as_index=False)["total_selling_price"]
        .sum()
        .sort_values("month")
    )
    fig = px.line(trend, x="month", y="total_selling_price", markers=True)
    fig.update_layout(yaxis_title="Total Selling Price", xaxis_title="Month")
    st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="Herbal & Ayurvedic Market Analysis", layout="wide")
    st.title("Market Analysis of Herbal & Ayurvedic Products")
    st.caption("End-to-end ML system: prediction, recommendation, forecasting, and BI dashboard.")

    missing = _need_files()
    if missing:
        st.warning(
            "Missing required files. Please run:\n"
            "1) `python scripts/generate_dataset.py`\n"
            "2) `python scripts/train_all.py`\n\n"
            f"Missing:\n- " + "\n- ".join(str(p.relative_to(ROOT)) for p in missing)
        )
        st.stop()

    data = load_raw()
    pipelines = load_pipelines()

    page = st.sidebar.radio(
        "Menu",
        ["Home (Recommendation)", "Dashboard", "Forecasting", "Filtered Data"],
    )

    if page == "Home (Recommendation)":
        page_home_recommendation(data, pipelines)
    elif page == "Dashboard":
        page_dashboard(data, pipelines)
    elif page == "Forecasting":
        page_forecasting(data)
    else:
        page_filtered_data(data)


if __name__ == "__main__":
    main()

