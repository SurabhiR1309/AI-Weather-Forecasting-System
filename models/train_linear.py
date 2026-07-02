import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("="*60)
print("WEATHER FORECAST ML")
print("="*60)

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------

df = pd.read_csv("../data/final_weather.csv")

print("\nDataset Loaded")

print(df.head())

print("\nShape :", df.shape)

# ---------------------------------------------------
# Encode Weather Condition
# ---------------------------------------------------

encoder = LabelEncoder()

df["WeatherCondition"] = encoder.fit_transform(df["WeatherCondition"])

joblib.dump(
    encoder,
    "../saved_models/weather_encoder.pkl"
)

# ---------------------------------------------------
# Feature Selection
# ---------------------------------------------------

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

# ---------------------------------------------------
# Train Test Split
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42

)

print("\nTraining Samples :", len(X_train))
print("Testing Samples :", len(X_test))

# ---------------------------------------------------
# Scaling
# ---------------------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

joblib.dump(

    scaler,

    "../saved_models/scaler.pkl"

)

# ---------------------------------------------------
# Train Model
# ---------------------------------------------------

print("\nTraining Linear Regression...\n")

model = LinearRegression()

model.fit(

    X_train,

    y_train

)

# ---------------------------------------------------
# Prediction
# ---------------------------------------------------

prediction = model.predict(X_test)

# ---------------------------------------------------
# Metrics
# ---------------------------------------------------

mae = mean_absolute_error(

    y_test,

    prediction

)

mse = mean_squared_error(

    y_test,

    prediction

)

rmse = mse ** 0.5

r2 = r2_score(

    y_test,

    prediction

)

print("="*50)

print("RESULTS")

print("="*50)

print(f"MAE  : {mae:.3f}")

print(f"MSE  : {mse:.3f}")

print(f"RMSE : {rmse:.3f}")

print(f"R²   : {r2:.3f}")

print("="*50)

# ---------------------------------------------------
# Save Model
# ---------------------------------------------------

joblib.dump(

    model,

    "../saved_models/linear_regression.pkl"

)

print("\nModel Saved Successfully.")