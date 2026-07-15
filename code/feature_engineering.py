import pandas as pd

# ==========================
# Load Clean Dataset
# ==========================

df = pd.read_csv("ecommerce_sale_clean.csv")

# Convert Order_Date to datetime
df["Order_Date"] = pd.to_datetime(df["Order_Date"])

# ==========================
# Date Features
# ==========================

df["Year"] = df["Order_Date"].dt.year
df["Month"] = df["Order_Date"].dt.month
df["Day"] = df["Order_Date"].dt.day
df["DayOfWeek"] = df["Order_Date"].dt.dayofweek
df["Quarter"] = df["Order_Date"].dt.quarter

# ==========================
# Discount Feature
# ==========================

df["High_Discount"] = (df["Discount_Percent"] >= 30).astype(int)

# ==========================
# Price Features
# ==========================

df["Price_After_Discount"] = (
    df["Price"] * (1 - df["Discount_Percent"] / 100)
)

# ==========================
# Average Rating by Category
# ==========================

df["Category_Avg_Rating"] = (
    df.groupby("Product_Category")["Rating"]
      .transform("mean")
)

# ==========================
# Average Price by Platform
# ==========================

df["Platform_Avg_Price"] = (
    df.groupby("Platform")["Price"]
      .transform("mean")
)

# ==========================
# Save Feature Engineered Dataset
# ==========================

df.to_csv("ecommerce_feature_engineered.csv", index=False)

print("Feature Engineering Completed Successfully")
print(df.head())