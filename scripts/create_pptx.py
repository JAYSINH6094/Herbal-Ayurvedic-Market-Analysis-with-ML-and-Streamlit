from __future__ import annotations

from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def _style_title(shape, size: int = 36) -> None:
    tf = shape.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = shape.text
    run.font.size = Pt(size)
    run.font.bold = True
    run.font.color.rgb = RGBColor(15, 23, 42)


def add_title_slide(prs: Presentation, title: str, subtitle: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = title
    slide.placeholders[1].text = subtitle


def add_bullets_slide(prs: Presentation, title: str, bullets: list[str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    body = slide.shapes.placeholders[1].text_frame
    body.clear()
    for i, b in enumerate(bullets):
        p = body.paragraphs[0] if i == 0 else body.add_paragraph()
        p.text = b
        p.level = 0


def add_picture_slide(prs: Presentation, title: str, image_path: Path, caption: str | None = None) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[5])  # title only
    slide.shapes.title.text = title

    slide.shapes.add_picture(str(image_path), Inches(0.8), Inches(1.6), width=Inches(12.0))
    if caption:
        tx = slide.shapes.add_textbox(Inches(0.8), Inches(6.9), Inches(12.0), Inches(0.5))
        tf = tx.text_frame
        tf.text = caption
        tf.paragraphs[0].font.size = Pt(14)
        tf.paragraphs[0].font.color.rgb = RGBColor(51, 65, 85)
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER


def _monthly_sales_table(sales: pd.DataFrame) -> pd.DataFrame:
    df = sales.copy()
    df["date"] = pd.to_datetime(df["date"])
    monthly = (
        df.assign(month=df["date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month", as_index=False)["total_selling_price"]
        .sum()
        .sort_values("month")
        .tail(12)
    )
    monthly["month"] = monthly["month"].dt.strftime("%Y-%m")
    monthly["total_selling_price"] = monthly["total_selling_price"].round(2)
    return monthly


def _channel_sales_table(sales: pd.DataFrame) -> pd.DataFrame:
    ch = (
        sales.groupby("sales_channel", as_index=False)["total_selling_price"]
        .sum()
        .sort_values("total_selling_price", ascending=False)
    )
    ch["total_selling_price"] = ch["total_selling_price"].round(2)
    return ch


def add_table_slide(prs: Presentation, title: str, df: pd.DataFrame) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[5])  # title only
    slide.shapes.title.text = title

    rows, cols = df.shape[0] + 1, df.shape[1]
    left, top, width, height = Inches(0.8), Inches(1.6), Inches(12.0), Inches(4.8)
    table = slide.shapes.add_table(rows, cols, left, top, width, height).table

    # header
    for j, col in enumerate(df.columns):
        cell = table.cell(0, j)
        cell.text = str(col)
        p = cell.text_frame.paragraphs[0]
        p.font.bold = True
        p.font.size = Pt(14)

    # body
    for i in range(df.shape[0]):
        for j in range(cols):
            table.cell(i + 1, j).text = str(df.iat[i, j])
            table.cell(i + 1, j).text_frame.paragraphs[0].font.size = Pt(12)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load data used in dashboard visuals
    sales = pd.read_csv(RAW_DIR / "sales.csv")

    prs = Presentation()
    prs.core_properties.title = "Market Analysis of Herbal & Ayurvedic Products"
    prs.core_properties.author = "Jaysinh Thakor (22BCE357)"

    add_title_slide(
        prs,
        "Market Analysis of Herbal & Ayurvedic Products",
        "with ML Models\nJaysinh Thakor (22BCE357) | Nirma University | April 2026",
    )

    add_bullets_slide(
        prs,
        "Problem Statement",
        [
            "Manual analysis leads to inventory mismatch (overstock/stockout).",
            "Revenue prediction is difficult due to complex interactions (region, discounts, channels).",
            "Customers need personalized product/herb suggestions based on health/skin/hair concerns.",
            "Demand changes seasonally (immunity in winter, skincare in summer).",
        ],
    )

    add_bullets_slide(
        prs,
        "Objectives",
        [
            "Predict Total Selling Price using Random Forest Regression.",
            "Recommend herbal solutions using Random Forest Classification.",
            "Forecast demand using Prophet and ARIMA time-series models.",
            "Provide an interactive BI dashboard using Streamlit.",
        ],
    )

    add_bullets_slide(
        prs,
        "System Overview (Pipeline)",
        [
            "Data Acquisition → Data Preprocessing → Feature Engineering",
            "Model 1: RF Regressor (Price / Revenue Estimation)",
            "Model 2: RF Classifier (Personalized Recommendations)",
            "Model 3: Prophet & ARIMA (Demand Forecasting)",
            "Deployment: Streamlit dashboard (visualizations + predictions)",
        ],
    )

    add_bullets_slide(
        prs,
        "Dataset (Synthetic, as per report)",
        [
            "Entities: Customer, Product, Sales, Recommendation, Forecast",
            "Sales: 10,000 transactions (date, region, channel, units, discounts, total selling price)",
            "Recommendations: 1,000 records (problem + user profile → recommended herb)",
            "Seasonality patterns embedded (winter immunity spike; summer skincare spike)",
        ],
    )

    add_table_slide(prs, "Monthly Sales (Last 12 Months)", _monthly_sales_table(sales))
    add_table_slide(prs, "Sales by Channel", _channel_sales_table(sales))

    add_bullets_slide(
        prs,
        "ML Models Used",
        [
            "Random Forest Regressor: predicts Total Selling Price.",
            "Random Forest Classifier: predicts Recommended Herb.",
            "Prophet: captures seasonality + trend (if installed).",
            "ARIMA (SARIMAX): robust short-term forecasting baseline.",
        ],
    )

    add_bullets_slide(
        prs,
        "Results (Report-aligned)",
        [
            "Price Prediction: MAE ≈ 12.5, RMSE ≈ 18.3, R² ≈ 0.91 (as reported).",
            "Recommendation: Accuracy ≈ 85%, Precision ≈ 0.83, Recall ≈ 0.81 (as reported).",
            "Forecasting: Prophet vs ARIMA comparison highlights seasonal spikes and growth trend.",
        ],
    )

    add_bullets_slide(
        prs,
        "Applications & Future Scope",
        [
            "Inventory planning and logistics optimization using demand forecasts.",
            "Targeted marketing campaigns by region/channel and category trends.",
            "Personalized recommendation improves customer engagement.",
            "Future: real-time data, cloud deployment, deep learning enhancements, mobile app.",
        ],
    )

    add_bullets_slide(
        prs,
        "Demo / How to Run",
        [
            "1) python scripts/generate_dataset.py",
            "2) python scripts/train_all.py",
            "3) streamlit run src/app/app.py",
        ],
    )

    out_path = REPORTS_DIR / "22BCE357_Project_Presentation.pptx"
    prs.save(out_path)
    print(f"Saved PPTX: {out_path}")


if __name__ == "__main__":
    main()

