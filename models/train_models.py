import warnings
warnings.filterwarnings("ignore")

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
    AdaBoostRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Optional Models
try:
    from xgboost import XGBRegressor
    xgb_available = True
except:
    xgb_available = False

try:
    from lightgbm import LGBMRegressor
    lgb_available = True
except:
    lgb_available = False


print("="*70)
print(" WEATHER FORECAST ML ")
print("="*70)

# --------------------------------------------------------
# Load Dataset
# --------------------------------------------------------

df = pd.read_csv("../data/final_weather.csv")

print("\nDataset Loaded Successfully")
print("Shape :", df.shape)

# --------------------------------------------------------
# Encode Weather Condition
# --------------------------------------------------------

encoder = LabelEncoder()

df["WeatherCondition"] = encoder.fit_transform(
    df["WeatherCondition"]
)

joblib.dump(
    encoder,
    "../saved_models/weather_encoder.pkl"
)

# --------------------------------------------------------
# Features
# --------------------------------------------------------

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

# --------------------------------------------------------
# Train Test Split
# --------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42

)

# --------------------------------------------------------
# Scaling
# --------------------------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(
    scaler,
    "../saved_models/scaler.pkl"
)

# --------------------------------------------------------
# Models
# --------------------------------------------------------

models = {

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        random_state=42
    ),

    "AdaBoost": AdaBoostRegressor(
        random_state=42
    )

}

if xgb_available:

    models["XGBoost"] = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )

if lgb_available:

    models["LightGBM"] = LGBMRegressor(
        random_state=42
    )

results = []

best_model = None
best_score = -999

print("\nTraining Started...\n")

# --------------------------------------------------------
# Training Loop
# --------------------------------------------------------

for name, model in models.items():

    print(f"Training {name}...")

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)

    mse = mean_squared_error(y_test, pred)

    rmse = mse ** 0.5

    r2 = r2_score(y_test, pred)

    results.append([

        name,
        round(mae,3),
        round(rmse,3),
        round(r2,3)

    ])

    filename = name.lower().replace(" ","_") + ".pkl"

    joblib.dump(

        model,

        "../saved_models/"+filename

    )

    if r2 > best_score:

        best_score = r2

        best_model = model

        best_name = name

print("\n")

print("="*70)

print("{:<25}{:<12}{:<12}{:<12}".format(

    "Model",

    "MAE",

    "RMSE",

    "R2"

))

print("="*70)

for row in results:

    print("{:<25}{:<12}{:<12}{:<12}".format(

        row[0],

        row[1],

        row[2],

        row[3]

    ))

print("="*70)

print("\nBest Model :", best_name)

print("Best R2 :", round(best_score,3))

joblib.dump(

    best_model,

    "../saved_models/best_model.pkl"

)

print("\nBest model saved.")