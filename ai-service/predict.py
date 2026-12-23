
import pandas as pd
import joblib
from datetime import datetime
from pathlib import Path

# Load saved model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "blood_demand_model.pkl"

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
area_encoder = saved_data["area_encoder"]
blood_encoder = saved_data["blood_encoder"]


def predict_demand(area, blood_group, prediction_date):

    # Validate area
    if area not in area_encoder.classes_:
        raise ValueError(f"Area '{area}' was not present in training data.")

    # Validate blood group
    if blood_group not in blood_encoder.classes_:
        raise ValueError(
            f"Blood group '{blood_group}' was not present in training data."
        )

    # Convert date
    date = pd.to_datetime(prediction_date)

    # Encode inputs
    area_encoded = area_encoder.transform([area])[0]
    blood_encoded = blood_encoder.transform([blood_group])[0]

    # Prepare features in the same order used during training
    features = pd.DataFrame([{
        "area_encoded": area_encoded,
        "blood_encoded": blood_encoded,
        "day": date.day,
        "month": date.month,
        "day_of_week": date.day_of_week
    }])

    # Predict demand
    prediction = model.predict(features)[0]

    # Demand cannot be negative
    prediction = max(0, prediction)

    return round(float(prediction), 2)


if __name__ == "__main__":

    print("\n===== BloodByTap Demand Prediction =====")

    area = input("Enter area (Andheri/Bandra/Kurla): ").strip()
    blood_group = input("Enter blood group (O+/A+/B+): ").strip()
    prediction_date = input("Enter date (YYYY-MM-DD): ").strip()

    try:
        result = predict_demand(area, blood_group, prediction_date)

        print("\nPrediction Result")
        print("-------------------------")
        print(f"Area: {area}")
        print(f"Blood Group: {blood_group}")
        print(f"Date: {prediction_date}")
        print(f"Predicted Demand: {result:.2f} units")

    except (ValueError, TypeError) as error:
        print(f"\nError: {error}")
