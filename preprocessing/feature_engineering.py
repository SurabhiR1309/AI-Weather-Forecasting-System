import pandas as pd
import numpy as np

print("Loading Cleaned Dataset...")

df = pd.read_csv("../data/cleaned_weather.csv")

# -------------------------------
# Convert Date
# -------------------------------

df["Date"] = pd.to_datetime(df["Date"])

# -------------------------------
# Temperature Lag Features
# -------------------------------

df["Temp_Lag1"] = df["Temperature"].shift(1)
df["Temp_Lag2"] = df["Temperature"].shift(2)
df["Temp_Lag3"] = df["Temperature"].shift(3)

# -------------------------------
# Humidity Lag
# -------------------------------

df["Humidity_Lag1"] = df["Humidity"].shift(1)

# -------------------------------
# Rainfall Lag
# -------------------------------

df["Rainfall_Lag1"] = df["Rainfall"].shift(1)

# -------------------------------
# Rolling Average
# -------------------------------

df["Temp_Rolling7"] = df["Temperature"].rolling(7).mean()
df["Temp_Rolling30"] = df["Temperature"].rolling(30).mean()

df["Humidity_Rolling7"] = df["Humidity"].rolling(7).mean()

# -------------------------------
# Temperature Difference
# -------------------------------

df["Temp_Change"] = df["Temperature"].diff()

# -------------------------------
# Pressure Difference
# -------------------------------

df["Pressure_Change"] = df["Pressure"].diff()

# -------------------------------
# Wind Category
# -------------------------------

def wind_category(speed):

    if speed < 5:
        return 0

    elif speed < 10:
        return 1

    elif speed < 15:
        return 2

    else:
        return 3

df["Wind_Category"] = df["WindSpeed"].apply(wind_category)

# -------------------------------
# Day Of Year
# -------------------------------

df["DayOfYear"] = df["Date"].dt.dayofyear

# -------------------------------
# Cyclic Encoding
# -------------------------------

df["Month_sin"] = np.sin(2*np.pi*df["Month"]/12)
df["Month_cos"] = np.cos(2*np.pi*df["Month"]/12)

df["Day_sin"] = np.sin(2*np.pi*df["DayOfYear"]/365)
df["Day_cos"] = np.cos(2*np.pi*df["DayOfYear"]/365)

# -------------------------------
# Weekend Feature
# -------------------------------

df["Weekend"] = df["Weekday"].isin(["Saturday","Sunday"]).astype(int)

# -------------------------------
# Target Variable
# -------------------------------

df["Target"] = df["Temperature"].shift(-1)

# -------------------------------
# Remove Missing Rows
# -------------------------------

df.dropna(inplace=True)

print("\nDataset Shape :", df.shape)

print("\nColumns")

print(df.columns)

# -------------------------------
# Save Dataset
# -------------------------------

df.to_csv("../data/final_weather.csv", index=False)

print("\nFeature Engineering Completed Successfully.")