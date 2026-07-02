import joblib
import pandas as pd

print("="*70)
print("WEATHER FORECAST PREDICTION")
print("="*70)

model=joblib.load("../saved_models/best_model.pkl")
scaler=joblib.load("../saved_models/scaler.pkl")
encoder=joblib.load("../saved_models/weather_encoder.pkl")

weather_condition=input("Weather Condition (Clear/Cloudy/Rain/Heavy Rain/Hot/Cold): ")

if weather_condition not in encoder.classes_:
    print("\nInvalid Weather Condition")
    print("\nAvailable Values:")
    for i in encoder.classes_:
        print("-",i)
    exit()

weather_condition=encoder.transform([weather_condition])[0]

temperature=float(input("Temperature (°C): "))
humidity=float(input("Humidity (%): "))
pressure=float(input("Pressure (hPa): "))
windspeed=float(input("Wind Speed (km/h): "))
cloudcover=float(input("Cloud Cover (%): "))
visibility=float(input("Visibility (km): "))
dewpoint=float(input("Dew Point (°C): "))
rainfall=float(input("Rainfall (mm): "))
month=int(input("Month : "))
day=int(input("Day : "))
quarter=((month-1)//3)+1

temp_lag1=float(input("Yesterday Temperature : "))
temp_lag2=float(input("2 Days Ago Temperature : "))
temp_lag3=float(input("3 Days Ago Temperature : "))

humidity_lag1=float(input("Yesterday Humidity : "))
rainfall_lag1=float(input("Yesterday Rainfall : "))

temp_rolling7=float(input("7-Day Avg Temperature : "))
temp_rolling30=float(input("30-Day Avg Temperature : "))
humidity_rolling7=float(input("7-Day Avg Humidity : "))

temp_change=temperature-temp_lag1
pressure_change=0

if windspeed<5:
    wind_category=0
elif windspeed<10:
    wind_category=1
elif windspeed<15:
    wind_category=2
else:
    wind_category=3

import math

month_sin=math.sin(2*math.pi*month/12)
month_cos=math.cos(2*math.pi*month/12)

day_of_year=(month-1)*30+day

day_sin=math.sin(2*math.pi*day_of_year/365)
day_cos=math.cos(2*math.pi*day_of_year/365)

weekend=0

sample=[[

temperature,
humidity,
pressure,
windspeed,
cloudcover,
visibility,
dewpoint,
rainfall,

weather_condition,

month,
day,
quarter,

temp_lag1,
temp_lag2,
temp_lag3,

humidity_lag1,
rainfall_lag1,

temp_rolling7,
temp_rolling30,
humidity_rolling7,

temp_change,
pressure_change,

wind_category,

month_sin,
month_cos,

day_sin,
day_cos,

weekend

]]

sample=scaler.transform(sample)

prediction=model.predict(sample)[0]

print("\n"+"="*70)
print("PREDICTION RESULT")
print("="*70)

print(f"Predicted Tomorrow Temperature : {prediction:.2f} °C")

if prediction<18:
    condition="Cold"

elif prediction<28:
    condition="Clear"

elif prediction<35:
    condition="Warm"

else:
    condition="Hot"

print("Forecast :",condition)

heat_index=prediction+(humidity*0.02)

print(f"Feels Like : {heat_index:.2f} °C")