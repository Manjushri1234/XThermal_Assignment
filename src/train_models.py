import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    r2_score
)

df = pd.read_csv("../data/thermal_dataset.csv")

print("\nDataset Preview:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nColumns:")
print(df.columns)
# Features (Input Variables)
X = df[[
    "TDP",
    "Air_Velocity",
    "TIM_Conductivity"
]]

# Targets (Output Variables)
y = df[[
    "Thermal_Resistance",
    "Junction_Temperature"
]]

print("\nFeatures (X):")
print(X.head())

print("\nTargets (y):")
print(y.head())
# Split dataset into Training and Testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

print("\nTraining Targets Shape:", y_train.shape)
print("Testing Targets Shape:", y_test.shape)
# -------------------------------
# Train Linear Regression Model
# -------------------------------

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)
joblib.dump(
    linear_model,
    "../models/linear_regression.pkl"
)

print("\nLinear Regression Model Trained Successfully!")
# Predict on Test Data

y_pred_linear = linear_model.predict(X_test)

print("\nFirst Five Predictions:")
print(y_pred_linear[:5])
print("\nActual Values:")
print(y_test.head())
# ==========================
# Evaluate Linear Regression
# ==========================

mae = mean_absolute_error(
    y_test,
    y_pred_linear
)

rmse = root_mean_squared_error(
    y_test,
    y_pred_linear
)

r2 = r2_score(
    y_test,
    y_pred_linear
)

print("\n========== Linear Regression Performance ==========")
print(f"MAE  : {mae:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"R² Score : {r2:.6f}")
# ==========================
# Train Random Forest Model
# ==========================

random_forest = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

random_forest.fit(X_train, y_train)

print("\nRandom Forest Model Trained Successfully!")
joblib.dump(
    random_forest,
    "../models/random_forest.pkl"
)

print("\nModels saved successfully!")
# Predict on Test Data

y_pred_rf = random_forest.predict(X_test)

print("\nFirst Five Random Forest Predictions:")
print(y_pred_rf[:5])
rf_mae = mean_absolute_error(
    y_test,
    y_pred_rf
)

rf_rmse = root_mean_squared_error(
    y_test,
    y_pred_rf
)

rf_r2 = r2_score(
    y_test,
    y_pred_rf
)

print("\n========== Random Forest Performance ==========")

print(f"MAE  : {rf_mae:.6f}")
print(f"RMSE : {rf_rmse:.6f}")
print(f"R² Score : {rf_r2:.6f}")
# ==========================
# Model Comparison
# ==========================

results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest"
    ],
    "MAE": [
        mae,
        rf_mae
    ],
    "RMSE": [
        rmse,
        rf_rmse
    ],
    "R2 Score": [
        r2,
        rf_r2
    ]
})

print("\n========== Model Comparison ==========")
print(results)

results.to_csv(
    "../report/model_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")