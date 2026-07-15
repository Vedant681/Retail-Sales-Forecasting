import os
import pandas as pd
import matplotlib.pyplot as plt

# ===========================================
# Create Folder to Save Charts
# ===========================================

os.makedirs("charts", exist_ok=True)

# ===========================================
# Convert Date Column
# ===========================================

df["Order_Date"] = pd.to_datetime(df["Order_Date"])

# ===========================================
# 1. Dataset Information
# ===========================================

print("="*50)
print("FIRST 5 ROWS")
print("="*50)
print(df.head())

print("\n")
print("="*50)
print("DATASET INFORMATION")
print("="*50)
print(df.info())

print("\n")
print("="*50)
print("STATISTICAL SUMMARY")
print("="*50)
print(df.describe())

# ===========================================
# 2. Missing Values
# ===========================================

print("\n")
print("="*50)
print("MISSING VALUES")
print("="*50)
print(df.isnull().sum())

# ===========================================
# 3. Daily Sales Trend
# ===========================================

daily_sales = df.groupby("Order_Date")["Units_Sold"].sum()

plt.figure(figsize=(12,5))
plt.plot(daily_sales.index, daily_sales.values, color="blue")
plt.title("Daily Units Sold")
plt.xlabel("Date")
plt.ylabel("Units Sold")
plt.grid(True)

plt.tight_layout()
plt.savefig("charts/01_daily_sales_trend.png", dpi=300)
plt.show()
plt.close()

# ===========================================
# 4. Product Category
# ===========================================

category = df.groupby("Product_Category")["Units_Sold"].mean()

plt.figure(figsize=(8,5))
category.plot(kind="bar")
plt.title("Average Units Sold by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Average Units Sold")

plt.tight_layout()
plt.savefig("charts/02_product_category.png", dpi=300)
plt.show()
plt.close()

# ===========================================
# 5. Sale Event Effect
# ===========================================

sale = df.groupby("Is_Sale_Event")["Units_Sold"].mean()

plt.figure(figsize=(5,4))
sale.plot(kind="bar")
plt.title("Sale Event Effect")
plt.ylabel("Average Units Sold")
plt.xticks([0,1],["No Sale","Sale"], rotation=0)

plt.tight_layout()
plt.savefig("charts/03_sale_event_effect.png", dpi=300)
plt.show()
plt.close()

# ===========================================
# 6. Price vs Units Sold
# ===========================================

plt.figure(figsize=(8,5))
plt.scatter(df["Price"], df["Units_Sold"], alpha=0.5)

plt.title("Price vs Units Sold")
plt.xlabel("Price")
plt.ylabel("Units Sold")

plt.tight_layout()
plt.savefig("charts/04_price_vs_units.png", dpi=300)
plt.show()
plt.close()

# ===========================================
# 7. Rating Distribution
# ===========================================

plt.figure(figsize=(6,4))
plt.hist(df["Rating"], bins=10)

plt.title("Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("charts/05_rating_distribution.png", dpi=300)
plt.show()
plt.close()

# ===========================================
# 8. Correlation Heatmap
# ===========================================

numeric = [
    "Price",
    "Discount_Percent",
    "Rating",
    "Review_Count",
    "Delivery_Days",
    "Units_Sold"
]

corr = df[numeric].corr()

plt.figure(figsize=(8,6))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)

plt.colorbar()

plt.xticks(range(len(numeric)), numeric, rotation=45)
plt.yticks(range(len(numeric)), numeric)

for i in range(len(numeric)):
    for j in range(len(numeric)):
        plt.text(
            j,
            i,
            round(corr.iloc[i, j], 2),
            ha="center",
            va="center",
            color="black"
        )

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("charts/06_correlation_heatmap.png", dpi=300)
plt.show()
plt.close()

# ===========================================
# Completed
# ===========================================

print("\n" + "="*50)
print("EDA Completed Successfully")
print("All charts saved in 'charts' folder.")
print("="*50)