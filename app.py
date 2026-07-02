from flask import Flask,render_template,request
import joblib
import math
import numpy as np

app=Flask(__name__)

model=joblib.load("saved_models/best_model.pkl")
scaler=joblib.load("saved_models/scaler.pkl")
encoder=joblib.load("saved_models/weather_encoder.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict",methods=["POST"])
def predict():

    temperature=float(request.form["temperature"])
    humidity=float(request.form["humidity"])
    pressure=float(request.form["pressure"])
    windspeed=float(request.form["windspeed"])
    cloudcover=float(request.form["cloudcover"])
    visibility=float(request.form["visibility"])
    dewpoint=float(request.form["dewpoint"])
    rainfall=float(request.form["rainfall"])

    weather=request.form["weather"]

    month=int(request.form["month"])
    day=int(request.form["day"])

    temp_lag1=float(request.form["temp_lag1"])
    temp_lag2=float(request.form["temp_lag2"])
    temp_lag3=float(request.form["temp_lag3"])

    humidity_lag1=float(request.form["humidity_lag1"])
    rainfall_lag1=float(request.form["rainfall_lag1"])

    temp_rolling7=float(request.form["temp_rolling7"])
    temp_rolling30=float(request.form["temp_rolling30"])
    humidity_rolling7=float(request.form["humidity_rolling7"])

    quarter=((month-1)//3)+1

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

    month_sin=math.sin(2*math.pi*month/12)
    month_cos=math.cos(2*math.pi*month/12)

    dayofyear=(month-1)*30+day

    day_sin=math.sin(2*math.pi*dayofyear/365)
    day_cos=math.cos(2*math.pi*dayofyear/365)

    weekend=0

    weather=encoder.transform([weather])[0]

    sample=[[
        temperature,
        humidity,
        pressure,
        windspeed,
        cloudcover,
        visibility,
        dewpoint,
        rainfall,
        weather,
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

    if prediction<18:
        forecast="Cold"

    elif prediction<28:
        forecast="Clear"

    elif prediction<35:
        forecast="Warm"

    else:
        forecast="Hot"

    heat_index=prediction+(humidity*0.02)

    feels_like=heat_index-(windspeed*0.2)

    return render_template(
        "result.html",
        prediction=round(prediction,2),
        forecast=forecast,
        heat_index=round(heat_index,2),
        feels_like=round(feels_like,2)
    )

if __name__=="__main__":
    app.run(debug=True)