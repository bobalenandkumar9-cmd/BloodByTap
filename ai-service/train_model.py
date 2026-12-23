

import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# 1. Load dataset
data = pd.read_csv("data/blood_requests.csv")

# 2. Validate and clean data
required_columns = ["date", "area", "blood_group", "units_requested"]

if not all(column in data.columns for column in required_columns):
    raise ValueError("CSV is missing required columns.")

data["date"] = pd.to_datetime(data["date"], errors="coerce")
data["units_requested"] = pd.to_numeric(
    data["units_requested"], errors="coerce"
)

data = data.dropna(subset=required_columns)

if data.empty:
    raise ValueError("No valid training records found.")

if (data["units_requested"] < 0).any():
    raise ValueError("Units requested cannot be negative.")

# 3. Extract date features
data["day"] = data["date"].dt.day
data["month"] = data["date"].dt.month
data["day_of_week"] = data["date"].dt.day_of_week

# 4. Encode area and blood group
area_encoder = LabelEncoder()
blood_encoder = LabelEncoder()

data["area_encoded"] = area_encoder.fit_transform(data["area"])
data["blood_encoded"] = blood_encoder.fit_transform(data["blood_group"])

# 5. Select features and target
X = data[
    ["area_encoded", "blood_encoded", "day", "month", "day_of_week"]
]
y = data["units_requested"]

if len(data) < 10:
    raise ValueError(
        "At least 10 records are needed for this initial training script. "
        "More historical data is strongly recommended."
    )

# 6. Split data for evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Train Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# 8. Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5

print("Model training completed!")
print(f"Mean Absolute Error: {mae:.2f} units")
print(f"Root Mean Squared Error: {rmse:.2f} units")

# 9. Save model and encoders
joblib.dump(
    {
        "model": model,
        "area_encoder": area_encoder,
        "blood_encoder": blood_encoder
    },
    "models/blood_demand_model.pkl"
)

print("Model saved successfully!")
