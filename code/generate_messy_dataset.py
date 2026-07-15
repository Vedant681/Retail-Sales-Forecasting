"""
generate_messy_dataset.py
---------------------------
Generates a realistic e-commerce sales dataset (Amazon/Flipkart-style)
with a genuine, learnable Units_Sold signal (price, discounts, ratings,
sale events, seasonality, recent-sales autocorrelation) -- and then
deliberately injects the kinds of messiness real exported CSVs have:

  - missing values (blank, "NA", "N/A", "null", "-")
  - inconsistent categorical casing/spacing ("amazon", "AMAZON ", " Flipkart")
  - inconsistent category spellings ("Electronics" vs "Electronic")
  - price stored as text with currency symbols/commas ("Rs.1,299.00")
  - mixed date formats (ISO, DD-MM-YYYY, MM/DD/YYYY)
  - duplicate rows
  - impossible/outlier values (negative price, rating > 5, 0 delivery days)
  - a stray unnamed index column (common pandas export artifact)

The underlying TRUE signal is generated first and is NOT touched by
the messiness step -- only formatting/quality is corrupted, so a
correct cleaning process can recover the real signal and a model can
legitimately reach R^2 > 0.7 on the cleaned data.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

platforms = ["Amazon", "Flipkart"]

CATEGORY_PROFILES = {
    "Mobile_Accessories": {"units": (30, 90),  "price": (199, 1499),  "rating": (3.6, 4.6)},
    "Electronics":        {"units": (10, 40),  "price": (999, 25000), "rating": (3.8, 4.7)},
    "Fashion_Apparel":    {"units": (25, 80),  "price": (299, 2999),  "rating": (3.5, 4.5)},
    "Footwear":           {"units": (20, 60),  "price": (499, 3999),  "rating": (3.6, 4.5)},
    "Home_Kitchen":       {"units": (15, 55),  "price": (199, 4999),  "rating": (3.7, 4.6)},
    "Beauty_Personal":    {"units": (30, 100), "price": (99, 1999),   "rating": (3.7, 4.7)},
    "Books":              {"units": (10, 45),  "price": (99, 899),    "rating": (3.9, 4.8)},
    "Grocery_Gourmet":    {"units": (40, 120), "price": (49, 999),    "rating": (3.6, 4.5)},
    "Toys_Games":         {"units": (15, 50),  "price": (199, 2499),  "rating": (3.6, 4.6)},
    "Sports_Fitness":     {"units": (10, 40),  "price": (299, 4999),  "rating": (3.6, 4.5)},
}
products = list(CATEGORY_PROFILES.keys())

start_date = pd.Timestamp("2023-01-01")
n_days = 730

SALE_WINDOWS = [
    ("2023-01-14", "2023-01-18"), ("2023-07-08", "2023-07-12"),
    ("2023-10-06", "2023-10-15"), ("2023-12-20", "2023-12-27"),
    ("2024-01-14", "2024-01-18"), ("2024-07-08", "2024-07-12"),
    ("2024-10-03", "2024-10-14"), ("2024-12-20", "2024-12-27"),
]
sale_dates = set()
for start, end in SALE_WINDOWS:
    for d in pd.date_range(start, end):
        sale_dates.add(d.normalize())


def generate_clean_data() -> pd.DataFrame:
    rows = []
    for platform in platforms:
        platform_base = np.random.uniform(0.85, 1.2)
        for product in products:
            profile = CATEGORY_PROFILES[product]
            product_base = np.random.uniform(*profile["units"])
            base_price = np.random.uniform(*profile["price"])
            base_rating = np.random.uniform(*profile["rating"])
            base_reviews = np.random.randint(50, 5000)
            base_delivery_days = np.random.choice([1, 2, 3, 4, 5], p=[0.25, 0.30, 0.25, 0.12, 0.08])
            prev_sales_history = []

            for day_idx in range(n_days):
                date = start_date + pd.Timedelta(days=day_idx)
                trend = 1 + 0.0004 * day_idx
                dow = date.dayofweek
                weekly_factor = 1.15 if dow >= 5 else 1.0
                month = date.month
                festive_factor = 1.35 if month in (10, 11, 12) else 1.0
                is_sale_day = date.normalize() in sale_dates
                discount_pct = np.random.uniform(30, 60) if is_sale_day else np.random.uniform(0, 15)
                price = base_price * (1 - discount_pct / 100) * np.random.uniform(0.98, 1.02)
                price_factor = (base_price / max(price, 1)) ** 0.6
                sale_event_factor = 2.2 if is_sale_day else 1.0
                rating = round(np.clip(base_rating + np.random.normal(0, 0.05), 1, 5), 1)
                review_count = base_reviews + day_idx * np.random.randint(0, 3)
                rating_factor = 0.7 + 0.3 * (rating / 5)
                delivery_days = max(1, base_delivery_days + np.random.choice([-1, 0, 0, 1]))
                delivery_factor = 1.15 if delivery_days <= 2 else (0.9 if delivery_days >= 5 else 1.0)
                payment_method = np.random.choice(
                    ["Prepaid_Card", "UPI", "Net_Banking", "Cash_on_Delivery"],
                    p=[0.25, 0.40, 0.10, 0.25],
                )
                if len(prev_sales_history) >= 7:
                    recent_avg = np.mean(prev_sales_history[-7:])
                    lag_ratio = np.clip(recent_avg / product_base, 0.5, 2.0)
                    lag_factor = 0.6 + 0.4 * lag_ratio
                else:
                    lag_factor = 1.0
                noise = np.random.normal(1.0, 0.08)

                units_sold = (
                    product_base * platform_base * trend * weekly_factor * festive_factor
                    * price_factor * sale_event_factor * rating_factor * delivery_factor
                    * lag_factor * noise
                )
                units_sold = max(0, round(units_sold))
                prev_sales_history.append(units_sold)

                rows.append({
                    "Order_Date": date, "Platform": platform, "Product_Category": product,
                    "Price": round(price, 2), "Discount_Percent": round(discount_pct, 1),
                    "Is_Sale_Event": int(is_sale_day), "Rating": rating,
                    "Review_Count": int(review_count), "Delivery_Days": int(delivery_days),
                    "Payment_Method": payment_method, "Units_Sold": units_sold,
                })
    return pd.DataFrame(rows)


def messify(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Corrupts formatting/quality WITHOUT touching the true underlying values
    except where explicitly injecting missingness/outliers/duplicates."""
    rng = np.random.RandomState(seed)
    df = df.copy()
    n = len(df)

    # 1. Inconsistent Platform casing/spacing
    platform_variants = {
        "Amazon": ["Amazon", "amazon", "AMAZON ", " Amazon"],
        "Flipkart": ["Flipkart", "flipkart", "FLIPKART", " Flipkart "],
    }
    df["Platform"] = df["Platform"].apply(
        lambda p: rng.choice(platform_variants[p])
    )

    # 2. Inconsistent category spelling for a few categories
    category_typos = {
        "Electronics": ["Electronics", "Electronic", "electronics "],
        "Fashion_Apparel": ["Fashion_Apparel", "Fashion_Apparell", "fashion_apparel"],
        "Beauty_Personal": ["Beauty_Personal", "Beauty_Personal_Care", "beauty_personal"],
    }
    def corrupt_category(cat):
        if cat in category_typos and rng.rand() < 0.35:
            return rng.choice(category_typos[cat])
        return cat
    df["Product_Category"] = df["Product_Category"].apply(corrupt_category)

    # 3. Price as messy text: currency symbol, commas, stray whitespace
    def messy_price(p):
        r = rng.rand()
        if r < 0.15:
            return f"Rs.{p:,.2f}"
        elif r < 0.25:
            return f" {p:.2f} "
        elif r < 0.30:
            return f"{p:,.2f}"
        return p
    df["Price"] = df["Price"].apply(messy_price)

    # 4. Mixed date formats
    def messy_date(d):
        r = rng.rand()
        if r < 0.4:
            return d.strftime("%Y-%m-%d")
        elif r < 0.7:
            return d.strftime("%d-%m-%Y")
        else:
            return d.strftime("%m/%d/%Y")
    df["Order_Date"] = df["Order_Date"].apply(messy_date)

    # 5. Inject missing values as blanks / "NA" / "N/A" / "null" / "-"
    missing_tokens = ["NA", "N/A", "null", "-", ""]
    for col in ["Rating", "Review_Count", "Delivery_Days", "Payment_Method"]:
        df[col] = df[col].astype(object)  # allow mixed str/number before injecting text
        mask = rng.rand(n) < 0.04  # ~4% missing per column
        df.loc[mask, col] = [rng.choice(missing_tokens) for _ in range(mask.sum())]

    # 6. Inject a handful of impossible/outlier values (data entry errors)
    outlier_idx = rng.choice(n, size=int(n * 0.01), replace=False)
    for idx in outlier_idx:
        choice = rng.randint(0, 4)
        if choice == 0:
            df.at[idx, "Rating"] = 7.0          # impossible rating
        elif choice == 1:
            df.at[idx, "Delivery_Days"] = 0      # impossible delivery time
        elif choice == 2:
            df.at[idx, "Discount_Percent"] = 150.0  # impossible discount
        else:
            df.at[idx, "Units_Sold"] = -5         # impossible negative sales

    # 7. Duplicate ~1.5% of rows (common export glitch)
    dup_rows = df.sample(frac=0.015, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    # 8. Shuffle row order (real exports aren't perfectly sorted) and add a
    #    stray "Unnamed: 0" index column, as pandas often creates on re-export
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "Unnamed: 0", range(len(df)))

    return df


if __name__ == "__main__":
    clean_df = generate_clean_data()
    messy_df = messify(clean_df)
    messy_df.to_csv("../data/raw/ecommerce_sales_raw.csv", index=False)
    print(f"Generated {len(messy_df)} rows (messy raw export)")
    print(messy_df.head(10))
    print("\nMissing value counts:")
    print(messy_df.isin(["NA", "N/A", "null", "-", ""]).sum() + messy_df.isna().sum())
