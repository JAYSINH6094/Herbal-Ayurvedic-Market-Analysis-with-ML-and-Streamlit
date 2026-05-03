from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

import numpy as np
import pandas as pd


Region = Literal["North", "South", "East", "West", "Central"]
SalesChannel = Literal["Online", "Retail", "Pharmacy", "Distributor"]


@dataclass(frozen=True)
class SyntheticConfig:
    seed: int = 22_357
    n_products: int = 60
    n_customers: int = 1_0000
    n_sales: int = 10_0000
    n_recommendations: int = 1_0000
    start_date: str = "2023-01-01"
    end_date: str = "2025-12-31"


PRODUCT_CATEGORIES = [
    "Skincare",
    "Haircare",
    "Wellness",
    "Immunity",
    "Digestive",
]

HERBS = [
    "Neem",
    "Amla",
    "Ashwagandha",
    "Tulsi",
    "Aloe Vera",
    "Turmeric",
    "Brahmi",
    "Sandalwood",
    "Shikakai",
    "Reetha",
    "Giloy",
    "Triphala",
    "Ginger",
    "Licorice",
    "Rose",
]

PROBLEMS = [
    "Acne",
    "Dandruff",
    "Hair Fall",
    "Stress",
    "Digestion",
    "Immunity",
    "Dry Skin",
    "Oily Skin",
    "Headache",
]

SKIN_TYPES = ["Dry", "Oily", "Combination", "Normal", "Sensitive"]
HAIR_TYPES = ["Dry", "Oily", "Curly", "Straight", "Normal"]
GENDERS = ["Male", "Female", "Other"]

REGIONS: list[Region] = ["North", "South", "East", "West", "Central"]
CHANNELS: list[SalesChannel] = ["Online", "Retail", "Pharmacy", "Distributor"]


def _date_range(cfg: SyntheticConfig) -> pd.DatetimeIndex:
    return pd.date_range(cfg.start_date, cfg.end_date, freq="D")


def generate_products(cfg: SyntheticConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    product_ids = [f"P{idx:04d}" for idx in range(1, cfg.n_products + 1)]

    category = rng.choice(PRODUCT_CATEGORIES, size=cfg.n_products, replace=True)
    base_unit_price = np.round(rng.uniform(60, 450, size=cfg.n_products), 2)

    adjective = rng.choice(
        ["Pure", "Organic", "Herbal", "Ayurvedic", "Natural", "Premium", "Classic"],
        size=cfg.n_products,
        replace=True,
    )
    herb = rng.choice(HERBS, size=cfg.n_products, replace=True)
    form = rng.choice(
        ["Capsules", "Oil", "Powder", "Soap", "Gel", "Tea", "Drops", "Cream", "Shampoo"],
        size=cfg.n_products,
        replace=True,
    )
    product_name = [f"{a} {h} {f}" for a, h, f in zip(adjective, herb, form)]

    return pd.DataFrame(
        {
            "product_id": product_ids,
            "product_name": product_name,
            "category": category,
            "base_unit_price": base_unit_price,
        }
    )


def generate_customers(cfg: SyntheticConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed + 1)
    customer_ids = [f"C{idx:05d}" for idx in range(1, cfg.n_customers + 1)]
    age = rng.integers(18, 60, size=cfg.n_customers)

    def to_age_group(a: int) -> str:
        if a <= 25:
            return "18-25"
        if a <= 40:
            return "26-40"
        return "40+"

    age_group = [to_age_group(int(a)) for a in age]

    return pd.DataFrame(
        {
            "customer_id": customer_ids,
            "age": age,
            "age_group": age_group,
            "skin_type": rng.choice(SKIN_TYPES, size=cfg.n_customers, replace=True),
            "hair_type": rng.choice(HAIR_TYPES, size=cfg.n_customers, replace=True),
            "gender": rng.choice(GENDERS, size=cfg.n_customers, replace=True),
        }
    )


def _seasonality_multiplier(d: pd.Timestamp, category: str) -> float:
    m = int(d.month)
    if category == "Immunity":
        return 1.35 if m in (11, 12, 1, 2) else 0.95
    if category == "Skincare":
        return 1.30 if m in (4, 5, 6, 7) else 0.98
    if category == "Haircare":
        return 1.15 if m in (6, 7, 8, 9) else 1.00
    if category == "Digestive":
        return 1.12 if m in (10, 11) else 1.00
    return 1.00


def generate_sales(cfg: SyntheticConfig, products: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed + 2)
    dates = _date_range(cfg)

    product_idx = rng.integers(0, len(products), size=cfg.n_sales)
    product_id = products.loc[product_idx, "product_id"].to_numpy()
    category = products.loc[product_idx, "category"].to_numpy()
    base_unit_price = products.loc[product_idx, "base_unit_price"].to_numpy()

    date = rng.choice(dates.to_numpy(), size=cfg.n_sales, replace=True)
    date = pd.to_datetime(date)

    region = rng.choice(REGIONS, size=cfg.n_sales, replace=True, p=[0.22, 0.22, 0.18, 0.20, 0.18])
    channel = rng.choice(CHANNELS, size=cfg.n_sales, replace=True, p=[0.42, 0.30, 0.18, 0.10])

    discount_pct = np.clip(rng.normal(loc=0.12, scale=0.08, size=cfg.n_sales), 0, 0.45)
    marketing_scheme = rng.choice(["None", "Festival", "Combo", "Influencer", "Coupon"], size=cfg.n_sales, replace=True)
    demand_density = rng.choice(["Low", "Medium", "High"], size=cfg.n_sales, replace=True, p=[0.25, 0.50, 0.25])

    density_mult = np.where(demand_density == "High", 1.20, np.where(demand_density == "Medium", 1.00, 0.85))
    channel_mult = np.where(channel == "Online", 1.10, np.where(channel == "Pharmacy", 0.95, 1.00))
    region_mult = np.where(region == "North", 1.05, np.where(region == "South", 1.03, 1.00))
    marketing_mult = np.select(
        [
            marketing_scheme == "Festival",
            marketing_scheme == "Combo",
            marketing_scheme == "Influencer",
            marketing_scheme == "Coupon",
        ],
        [1.18, 1.10, 1.08, 1.06],
        default=1.00,
    )
    seasonal_mult = np.array([_seasonality_multiplier(d, c) for d, c in zip(date, category)])

    lam = 2.2 * density_mult * channel_mult * region_mult * marketing_mult * seasonal_mult * (1 + 1.8 * discount_pct)
    units_sold = rng.poisson(lam=np.clip(lam, 0.2, 20.0)).astype(int) + 1

    unit_price = np.round(base_unit_price * (1 - discount_pct), 2)
    noise = rng.normal(loc=0.0, scale=0.03, size=cfg.n_sales)
    total_selling_price = np.round(units_sold * unit_price * (1 + noise), 2)

    transaction_id = [f"T{idx:06d}" for idx in range(1, cfg.n_sales + 1)]

    return pd.DataFrame(
        {
            "transaction_id": transaction_id,
            "product_id": product_id,
            "date": date,
            "region": region,
            "sales_channel": channel,
            "category": category,
            "base_unit_price": base_unit_price,
            "discount_pct": np.round(discount_pct, 4),
            "marketing_scheme": marketing_scheme,
            "demand_density": demand_density,
            "units_sold": units_sold,
            "unit_price": unit_price,
            "total_selling_price": total_selling_price,
        }
    )


def _recommendation_map(problem: str) -> list[str]:
    mapping: dict[str, list[str]] = {
        "Acne": ["Neem", "Sandalwood", "Turmeric", "Aloe Vera"],
        "Dry Skin": ["Aloe Vera", "Rose", "Licorice"],
        "Oily Skin": ["Neem", "Sandalwood", "Tulsi"],
        "Dandruff": ["Reetha", "Shikakai", "Neem"],
        "Hair Fall": ["Amla", "Brahmi", "Ashwagandha"],
        "Stress": ["Ashwagandha", "Brahmi", "Tulsi"],
        "Digestion": ["Triphala", "Ginger", "Licorice"],
        "Immunity": ["Giloy", "Tulsi", "Turmeric"],
        "Headache": ["Brahmi", "Ginger", "Tulsi"],
    }
    return mapping.get(problem, ["Tulsi"])


def _choose_recommended_herb(rng: np.random.Generator, problem: str, skin_type: str, hair_type: str) -> str:
    # 85%: deterministic (learnable) mapping; 15%: noisy alternative (realistic overlap).
    base = _recommendation_map(problem)
    if rng.random() < 0.85:
        if problem in ("Acne", "Oily Skin") and skin_type in ("Oily", "Combination"):
            return "Neem"
        if problem in ("Dry Skin",) and skin_type in ("Dry", "Sensitive"):
            return "Aloe Vera"
        if problem in ("Dandruff",) and hair_type in ("Oily", "Normal"):
            return "Reetha"
        if problem in ("Hair Fall",) and hair_type in ("Dry", "Curly", "Straight"):
            return "Amla"
        if problem in ("Stress",):
            return "Ashwagandha"
        if problem in ("Immunity",):
            return "Giloy"
        if problem in ("Digestion",):
            return "Triphala"
        return base[0]
    return rng.choice(base)


def generate_recommendations(
    cfg: SyntheticConfig,
    customers: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed + 3)

    cust_idx = rng.integers(0, len(customers), size=cfg.n_recommendations)
    c = customers.loc[cust_idx].reset_index(drop=True)

    problem = rng.choice(PROBLEMS, size=cfg.n_recommendations, replace=True)
    recommended_herb = [
        _choose_recommended_herb(rng, p, s, h)
        for p, s, h in zip(problem, c["skin_type"].to_numpy(), c["hair_type"].to_numpy())
    ]

    # Link to a plausible product (not strictly required, but aligns with ERD)
    herb_to_product_ids: dict[str, list[str]] = {}
    for _, row in products.iterrows():
        for h in HERBS:
            if h.lower() in str(row["product_name"]).lower():
                herb_to_product_ids.setdefault(h, []).append(str(row["product_id"]))

    product_id = []
    for h in recommended_herb:
        candidates = herb_to_product_ids.get(h, [])
        product_id.append(rng.choice(candidates) if candidates else rng.choice(products["product_id"].to_numpy()))

    rec_id = [f"R{idx:05d}" for idx in range(1, cfg.n_recommendations + 1)]

    start = datetime.fromisoformat(cfg.start_date)
    end = datetime.fromisoformat(cfg.end_date)
    total_seconds = int((end - start).total_seconds())
    timestamps = [start + timedelta(seconds=int(rng.integers(0, total_seconds))) for _ in range(cfg.n_recommendations)]

    out = pd.DataFrame(
        {
            "rec_id": rec_id,
            "customer_id": c["customer_id"].to_numpy(),
            "age_group": c["age_group"].to_numpy(),
            "skin_type": c["skin_type"].to_numpy(),
            "hair_type": c["hair_type"].to_numpy(),
            "gender": c["gender"].to_numpy(),
            "problem": problem,
            "recommended_herb": recommended_herb,
            "product_id": product_id,
            "timestamp": pd.to_datetime(timestamps),
        }
    )
    return out

