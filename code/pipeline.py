from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Categorical Columns
categorical_features = [
    "Platform",
    "Product_Category",
    "Payment_Method"
]

# Numerical Columns
numerical_features = [
    "Price",
    "Discount_Percent",
    "Rating",
    "Review_Count",
    "Delivery_Days",
    "Is_Sale_Event",
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "Quarter",
    "High_Discount",
    "Price_After_Discount",
    "Category_Avg_Rating",
    "Platform_Avg_Price"
]

# Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)