import pandas as pd
import numpy as np

# Reproducibility
np.random.seed(42)

# Generate dates
dates = pd.date_range(start="2025-01-01", end="2026-12-31", freq="D")

data = []

for date in dates:

    month = date.month

    # Temperature by season
    if month in [3,4,5]:
        temp = np.random.normal(35,3)

    elif month in [6,7,8,9]:
        temp = np.random.normal(30,2)

    elif month in [10,11]:
        temp = np.random.normal(28,2)

    else:
        temp = np.random.normal(22,3)

    temp = round(temp,1)

    humidity = np.random.randint(35,95)

    pressure = round(np.random.normal(1012,6),1)

    wind = round(np.random.uniform(2,18),1)

    cloud = np.random.randint(0,100)

    visibility = round(np.random.uniform(3,10),1)

    dew = round(temp-np.random.uniform(2,10),1)

    # Rainfall
    if month in [6,7,8,9]:
        rain = round(np.random.uniform(5,120),1)
    else:
        rain = round(np.random.uniform(0,15),1)

    # Weather condition

    if rain>60:
        condition="Heavy Rain"

    elif rain>15:
        condition="Rain"

    elif cloud>80:
        condition="Cloudy"

    elif temp>37:
        condition="Hot"

    elif temp<18:
        condition="Cold"

    else:
        condition="Clear"

    data.append([
        date.strftime("%Y-%m-%d"),
        temp,
        humidity,
        pressure,
        wind,
        cloud,
        visibility,
        dew,
        rain,
        condition
    ])

columns=[
    "Date",
    "Temperature",
    "Humidity",
    "Pressure",
    "WindSpeed",
    "CloudCover",
    "Visibility",
    "DewPoint",
    "Rainfall",
    "WeatherCondition"
]

df=pd.DataFrame(data,columns=columns)

df.to_csv("weather.csv",index=False)

print(df.head())

print()

print(df.tail())

print()

print("Rows :",len(df))