from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.synthetic import (  # noqa: E402
    SyntheticConfig,
    generate_customers,
    generate_products,
    generate_recommendations,
    generate_sales,
)


def main() -> None:
    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    cfg = SyntheticConfig()

    products = generate_products(cfg)
    customers = generate_customers(cfg)
    sales = generate_sales(cfg, products)
    recommendations = generate_recommendations(cfg, customers, products)

    products.to_csv(raw_dir / "products.csv", index=False)
    customers.to_csv(raw_dir / "customers.csv", index=False)
    sales.to_csv(raw_dir / "sales.csv", index=False)
    recommendations.to_csv(raw_dir / "recommendations.csv", index=False)

    print("Generated datasets:")
    for p in ["products.csv", "customers.csv", "sales.csv", "recommendations.csv"]:
        print(f"- {raw_dir / p}")


if __name__ == "__main__":
    main()

