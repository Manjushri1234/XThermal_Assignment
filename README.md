# Heat Sink Thermal Performance Prediction using Machine Learning

## Project Overview

This project predicts the thermal performance of a CPU heat sink using Machine Learning models.

A physics-based heat sink model is first used to generate synthetic thermal data by varying important operating parameters. The generated dataset is then used to train Machine Learning models that can accurately predict:

- Thermal Resistance (°C/W)
- Junction Temperature (°C)

The objective is to replace repeated thermal calculations with a fast ML surrogate model.

---

## Project Structure

```
XThermal_Assignment/

├── data/
│   └── thermal_dataset.csv
│
├── models/
│   ├── linear_regression.pkl
│   └── random_forest.pkl
│
├── outputs/
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   ├── actual_vs_predicted.png
│   └── residual_plot.png
│
├── report/
│   └── model_comparison.csv
│
├── src/
│   ├── heat_sink_model.py
│   ├── dataset_generator.py
│   ├── train_models.py
│   └── analysis.py
│
├── README.md
└── requirements.txt
```

---

## Input Parameters

The following parameters are used to generate the dataset:

- Thermal Design Power (TDP)
- Air Velocity
- TIM Conductivity

---

## Output Parameters

The trained models predict:

- Thermal Resistance
- Junction Temperature

---

## Dataset Generation

The dataset was generated using the physics-based thermal model by varying:

- TDP: 30 W to 250 W
- Air Velocity: 0.5 m/s to 15 m/s
- TIM Conductivity: 1 W/mK to 12 W/mK

Total Samples Generated:

**8280**

---

## Machine Learning Models

Two regression models were trained:

### Linear Regression

Used as a baseline model.

Performance:

- MAE: 1.1348
- RMSE: 1.5610
- R² Score: 0.8454

---

### Random Forest Regressor

Used as the final surrogate model.

Performance:

- MAE: 0.0528
- RMSE: 0.1354
- R² Score: 0.9982

---

## Results

The Random Forest model significantly outperformed Linear Regression and achieved excellent prediction accuracy.

---

## Generated Visualizations

The project generates:

- Correlation Heatmap
- Feature Importance Plot
- Actual vs Predicted Plot
- Residual Plot

---

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

---

## Conclusion

A Machine Learning surrogate model was successfully developed for thermal prediction.

Among the evaluated models, the Random Forest Regressor achieved the highest prediction accuracy and can estimate thermal performance much faster than repeatedly executing the analytical thermal model.
