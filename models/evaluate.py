import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -------------------------------
# Create results folder
# -------------------------------

os.makedirs("../results", exist_ok=True)

print("="*60)
print("MODEL EVALUATION")
print("="*60)

# -------------------------------
# Load Dataset
# -------------------------------

df = pd.read_csv("../data/final_weather.csv")

# -------------------------------
# Encode
# -------------------------------

encoder = LabelEncoder()

df["WeatherCondition"] = encoder.fit_transform(
    df["WeatherCondition"]
)

# -------------------------------
# Features
# -------------------------------

features = [

    "Temperature",
    "Humidity",
    "Pressure",
    "WindSpeed",
    "CloudCover",
    "Visibility",
    "DewPoint",
    "Rainfall",

    "WeatherCondition",

    "Month",
    "Day",
    "Quarter",

    "Temp_Lag1",
    "Temp_Lag2",
    "Temp_Lag3",

    "Humidity_Lag1",

    "Rainfall_Lag1",

    "Temp_Rolling7",
    "Temp_Rolling30",

    "Humidity_Rolling7",

    "Temp_Change",
    "Pressure_Change",

    "Wind_Category",

    "Month_sin",
    "Month_cos",

    "Day_sin",
    "Day_cos",

    "Weekend"

]

X = df[features]

y = df["Target"]

# -------------------------------
# Split
# -------------------------------

X_train,X_test,y_train,y_test=train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42

)

# -------------------------------
# Scale
# -------------------------------

scaler=joblib.load("../saved_models/scaler.pkl")

X_test=scaler.transform(X_test)

# -------------------------------
# Load Best Model
# -------------------------------

model=joblib.load("../saved_models/best_model.pkl")

prediction=model.predict(X_test)

# -------------------------------
# Metrics
# -------------------------------

mae=mean_absolute_error(y_test,prediction)

mse=mean_squared_error(y_test,prediction)

rmse=mse**0.5

r2=r2_score(y_test,prediction)

print()

print("MAE :",round(mae,3))

print("RMSE :",round(rmse,3))

print("R2 :",round(r2,3))

# -------------------------------
# Actual vs Predicted
# -------------------------------

plt.figure(figsize=(12,6))

plt.plot(

    y_test.values,

    label="Actual"

)

plt.plot(

    prediction,

    label="Predicted"

)

plt.legend()

plt.title("Actual vs Predicted")

plt.savefig("../results/actual_vs_predicted.png")

plt.close()

print("Saved Actual vs Predicted")

# -------------------------------
# Residual Plot
# -------------------------------

residuals=y_test-prediction

plt.figure(figsize=(10,6))

plt.scatter(

    prediction,

    residuals

)

plt.axhline(

    y=0,

    linestyle="--"

)

plt.xlabel("Predicted")

plt.ylabel("Residual")

plt.title("Residual Plot")

plt.savefig("../results/residual_plot.png")

plt.close()

print("Saved Residual Plot")
# -------------------------------
# Feature Importance
# -------------------------------

if hasattr(model,"feature_importances_"):

    importance=model.feature_importances_

    plt.figure(figsize=(14,7))

    plt.barh(

        features,

        importance

    )

    plt.title("Feature Importance")

    plt.tight_layout()

    plt.savefig("../results/feature_importance.png")

    plt.close()

    print("Saved Feature Importance")
    # -------------------------------
# Correlation Heatmap
# -------------------------------

corr=df.corr(numeric_only=True)

plt.figure(figsize=(15,12))

plt.imshow(corr)

plt.xticks(

    range(len(corr.columns)),

    corr.columns,

    rotation=90

)

plt.yticks(

    range(len(corr.columns)),

    corr.columns

)

plt.colorbar()

plt.tight_layout()

plt.savefig("../results/correlation_heatmap.png")

plt.close()

print("Saved Correlation Heatmap")

# -------------------------------
# Error Distribution
# -------------------------------

errors=prediction-y_test

plt.figure(figsize=(10,6))

plt.hist(

    errors,

    bins=25

)

plt.title("Prediction Error Distribution")

plt.savefig("../results/error_distribution.png")

plt.close()

print("Saved Error Distribution")
# -------------------------------
# Scatter Plot
# -------------------------------

plt.figure(figsize=(8,8))

plt.scatter(

    y_test,

    prediction

)

plt.xlabel("Actual")

plt.ylabel("Predicted")

plt.title("Prediction Scatter")

plt.savefig("../results/prediction_scatter.png")

plt.close()

print("Saved Scatter Plot")

print("\nAll Evaluation Graphs Saved Successfully")