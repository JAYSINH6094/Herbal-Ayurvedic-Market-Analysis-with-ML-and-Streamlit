# Market Analysis of Herbal & Ayurvedic Products (ML + Streamlit)

This project implements the complete system described in **“Market Analysis of Herbal & Ayurvedic Products with ML Models”**:

- **Revenue / Total Selling Price prediction** using **Random Forest Regressor**
- **Personalized herbal recommendation** using **Random Forest Classifier**
- **Demand forecasting** using **Prophet (if installed) + ARIMA** as a fallback/comparison
- **Interactive dashboard** built in **Streamlit**

It also includes a **self-generated synthetic dataset** aligned to the report’s entity model (Customer, Product, Sales, Recommendation, Forecast).

## Folder structure

- `data/raw/`: generated CSV datasets
- `data/processed/`: processed datasets used for training
- `models/`: serialized models + encoders
- `src/`: python package code
- `scripts/`: runnable scripts (dataset generation, training)

## Setup

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Generate dataset

```bash
python scripts/generate_dataset.py
```

This creates:
- `data/raw/products.csv`
- `data/raw/customers.csv`
- `data/raw/sales.csv` (10,000 rows)
- `data/raw/recommendations.csv` (1,000 rows)

## Train models

```bash
python scripts/train_all.py
```

Outputs go to `models/`:
- `rf_price_pipeline.joblib`
- `rf_reco_pipeline.joblib`
- `arima_model.pkl`
- `prophet_model.pkl` (only if `prophet` is installed)

## Deploy with Streamlit

1. Activate your Python environment and install dependencies:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. If required files are missing, regenerate data and train models:

```bash
python scripts/generate_dataset.py
python scripts/train_all.py
```

3. Start the Streamlit app:

```bash
streamlit run src/app/app.py
```

4. Open the app in your browser at `http://localhost:8501`.

### Streamlit Cloud deployment

- Push this repository to GitHub.
- In Streamlit Cloud, create a new app and set the entrypoint to `src/app/app.py`.
- Use `requirements.txt` for dependencies.

## Run the Streamlit dashboard

```bash
streamlit run src/app/app.py
```

## Notes

- Dataset is **synthetic** (as stated in your report) but generated with realistic constraints:
  - seasonality (winter immunity spike, summer skincare spike)
  - discounts influence sales volume
  - region + channel differences
  - recommendation mapping between problems (acne, hair fall, stress, etc.) and herbs (neem, amla, ashwagandha, …)

