import pandas as pd

print("Loading Dataset...")

df = pd.read_csv("../data/weather.csv")

print(df.head())

print("\nShape :",df.shape)

print("\nMissing Values")

print(df.isnull().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)

# Convert Date
df["Date"]=pd.to_datetime(df["Date"])

# Date Features

df["Year"]=df["Date"].dt.year

df["Month"]=df["Date"].dt.month

df["Day"]=df["Date"].dt.day

df["Weekday"]=df["Date"].dt.day_name()

df["WeekNumber"]=df["Date"].dt.isocalendar().week

df["Quarter"]=df["Date"].dt.quarter

# Fill Missing Values

df.ffill(inplace=True)

print("\nNew Shape :",df.shape)

df.to_csv("../data/cleaned_weather.csv",index=False)

print("\nSaved Successfully")