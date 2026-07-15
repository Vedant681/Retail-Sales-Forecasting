import os
import joblib
import pandas as pd

# ==========================
# Feature Names
# ==========================

CATEGORICAL_FEATURES = [
    "Platform",
    "Product_Category",
    "Payment_Method"
]

NUMERIC_FEATURES = [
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

REQUIRED_FIELDS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# ==========================
# Model Path
# ==========================

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "sales_prediction_model.pkl"
)

_model = None


# ==========================
# Load Model
# ==========================

def get_model():
    global _model

    if _model is None:
        _model = joblib.load(MODEL_PATH)

    return _model


# ==========================
# Prediction Function
# ==========================

def predict_units(payload: dict) -> float:

    # Check missing columns
    missing = [col for col in REQUIRED_FIELDS if col not in payload]

    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    # Create dataframe in correct column order
    input_df = pd.DataFrame([payload])[REQUIRED_FIELDS]

    # Load model
    model = get_model()

    # Predict
    prediction = model.predict(input_df)[0]

    # Return prediction
    return round(max(0, float(prediction)), 2)