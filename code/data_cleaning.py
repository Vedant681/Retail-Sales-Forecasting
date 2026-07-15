import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import joblib

# ==========================
# Load Dataset
# ==========================

df = pd.read_csv("ecommerce_sales_raw.csv")

print("Original Shape:", df.shape)

# ==========================
# Remove Duplicate Rows
# ==========================

df = df.drop_duplicates()

# ==========================
# Handle Missing Values
# ==========================

# Replace common missing value symbols
df.replace(["NA", "N/A", "null", "NULL", "-", ""], np.nan, inplace=True)

# Remove rows with missing values
df.dropna(inplace=True)

# ==========================
# Clean Price Column
# ==========================

df["Price"] = (
    df["Price"]
    .astype(str)
    .str.replace("₹", "", regex=False)
    .str.replace("Rs.", "", regex=False)
    .str.replace(",", "", regex=False)
)

df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

# ==========================
# Convert Date Column
# ==========================

df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")

# ==========================
# Convert Numeric Columns
# ==========================

numeric_cols = [
    "Discount_Percent",
    "Rating",
    "Review_Count",
    "Delivery_Days",
    "Units_Sold",
    "Is_Sale_Event"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove rows created as NaN after conversion
df.dropna(inplace=True)

# ==========================
# Standardize Text Columns
# ==========================

df["Platform"] = df["Platform"].str.strip().str.title()

df["Product_Category"] = df["Product_Category"].str.strip().str.title()

df["Payment_Method"] = df["Payment_Method"].str.strip().str.title()

# ==========================
# Remove Invalid Values
# ==========================

df = df[df["Price"] > 0]
df = df[df["Units_Sold"] >= 0]
df = df[df["Discount_Percent"].between(0, 100)]
df = df[df["Rating"].between(1, 5)]
df = df[df["Delivery_Days"] >= 1]

# ==========================
# Reset Index
# ==========================

df.reset_index(drop=True, inplace=True)

# ==========================
# Save Clean Dataset
# ==========================

df.to_csv("ecommerce_sale_clean.csv", index=False)

print("\nCleaning Completed Successfully!")
print("Final Shape:", df.shape)

# Display first 5 rows
df.head()