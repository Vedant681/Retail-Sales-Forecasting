import os
import sys

from flask import Flask, render_template, request, jsonify

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predict import predict_units, get_model

app = Flask(__name__)

# Load model once
get_model()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        payload = {

            "Platform": request.form["Platform"],
            "Product_Category": request.form["Product_Category"],
            "Payment_Method": request.form["Payment_Method"],

            "Price": float(request.form["Price"]),
            "Discount_Percent": float(request.form["Discount_Percent"]),
            "Rating": float(request.form["Rating"]),
            "Review_Count": int(request.form["Review_Count"]),
            "Delivery_Days": int(request.form["Delivery_Days"]),
            "Is_Sale_Event": int(request.form["Is_Sale_Event"]),
            "Year": int(request.form["Year"]),
            "Month": int(request.form["Month"]),
            "Day": int(request.form["Day"]),
            "DayOfWeek": int(request.form["DayOfWeek"]),
            "Quarter": int(request.form["Quarter"]),
            "High_Discount": int(request.form["High_Discount"]),
            "Price_After_Discount": float(request.form["Price_After_Discount"]),
            "Category_Avg_Rating": float(request.form["Category_Avg_Rating"]),
            "Platform_Avg_Price": float(request.form["Platform_Avg_Price"])

        }

        prediction = predict_units(payload)

        return render_template(
            "index.html",
            prediction=round(prediction, 2)
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction=f"Error : {e}"
        )


@app.route("/api/predict", methods=["POST"])
def api_predict():

    payload = request.get_json()

    prediction = predict_units(payload)

    return jsonify({
        "predicted_units_sold": prediction
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True)