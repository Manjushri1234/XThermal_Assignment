# ==========================
# Load Libraries
# ==========================

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split


# ==========================
# Create Output Folder
# ==========================

os.makedirs("../outputs", exist_ok=True)


# ==========================
# Load Dataset
# ==========================

df = pd.read_csv("../data/thermal_dataset.csv")

print("Dataset Preview:")
print(df.head())

print("\nDataset Shape:", df.shape)


# ==========================
# Correlation Analysis
# ==========================

correlation_matrix = df.corr()

print("\nCorrelation Matrix:")
print(correlation_matrix)

plt.figure(figsize=(8,6))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("../outputs/correlation_heatmap.png")

plt.show()

print("\nCorrelation Heatmap saved successfully!")


# ==========================
# Load Random Forest Model
# ==========================

rf_model = joblib.load("../models/random_forest.pkl")


# ==========================
# Feature Importance
# ==========================

X = df[
    [
        "TDP",
        "Air_Velocity",
        "TIM_Conductivity"
    ]
]

feature_names = X.columns

feature_importance = rf_model.feature_importances_

print("\nFeature Importance:")

for feature, importance in zip(feature_names, feature_importance):
    print(f"{feature}: {importance:.4f}")

plt.figure(figsize=(7,5))

plt.bar(
    feature_names,
    feature_importance
)

plt.title("Random Forest Feature Importance")

plt.xlabel("Features")

plt.ylabel("Importance")

plt.tight_layout()

plt.savefig("../outputs/feature_importance.png")

plt.show()

print("\nFeature Importance plot saved successfully!")


# ==========================
# Actual vs Predicted
# ==========================

y = df[
    [
        "Thermal_Resistance",
        "Junction_Temperature"
    ]
]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

y_pred = rf_model.predict(X_test)

plt.figure(figsize=(7,6))

plt.scatter(
    y_test["Junction_Temperature"],
    y_pred[:,1],
    alpha=0.5
)

plt.plot(
    [
        y_test["Junction_Temperature"].min(),
        y_test["Junction_Temperature"].max()
    ],
    [
        y_test["Junction_Temperature"].min(),
        y_test["Junction_Temperature"].max()
    ],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual Junction Temperature")

plt.ylabel("Predicted Junction Temperature")

plt.title("Actual vs Predicted (Random Forest)")

plt.tight_layout()

plt.savefig("../outputs/actual_vs_predicted.png")

plt.show()

print("\nActual vs Predicted plot saved successfully!")


# ==========================
# Residual Analysis
# ==========================

residuals = y_test["Junction_Temperature"] - y_pred[:,1]

plt.figure(figsize=(7,6))

plt.scatter(
    y_pred[:,1],
    residuals,
    alpha=0.5
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.xlabel("Predicted Junction Temperature")

plt.ylabel("Residual Error")

plt.title("Residual Plot")

plt.tight_layout()

plt.savefig("../outputs/residual_plot.png")

plt.show()

print("\nResidual Plot saved successfully!")