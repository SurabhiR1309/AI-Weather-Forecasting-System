import os
import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

print("="*70)
print("MULTI-DAY WEATHER FORECAST")
print("="*70)

MODEL_PATH="../saved_models/lstm_weather.keras"
SCALER_PATH="../saved_models/lstm_scaler.pkl"
DATA_PATH="../data/final_weather.csv"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("LSTM model not found.")

model=load_model(MODEL_PATH)
scaler=joblib.load(SCALER_PATH)

df=pd.read_csv(DATA_PATH)

temperature=df["Temperature"].values.reshape(-1,1)

scaled=scaler.transform(temperature)

sequence_length=7

last_sequence=scaled[-sequence_length:]

future_days=7

predictions=[]

current_sequence=last_sequence.copy()

for i in range(future_days):

    x=current_sequence.reshape(1,sequence_length,1)

    pred=model.predict(x,verbose=0)

    predictions.append(pred[0][0])

    current_sequence=np.vstack((current_sequence[1:],pred))

predictions=np.array(predictions).reshape(-1,1)

forecast=scaler.inverse_transform(predictions)

last_date=pd.to_datetime(df["Date"].iloc[-1])

forecast_dates=pd.date_range(
    start=last_date+pd.Timedelta(days=1),
    periods=future_days
)

forecast_df=pd.DataFrame({
    "Date":forecast_dates,
    "ForecastTemperature":forecast.flatten().round(2)
})

print("\nForecast\n")
print(forecast_df)

os.makedirs("../results",exist_ok=True)

forecast_df.to_csv(
    "../results/7_day_forecast.csv",
    index=False
)

print("\nForecast saved successfully.")