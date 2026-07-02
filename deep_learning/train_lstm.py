import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.callbacks import EarlyStopping
print("="*60)
print("LSTM WEATHER FORECAST")
print("="*60)

df=pd.read_csv("../data/final_weather.csv")

temperature=df["Temperature"].values.reshape(-1,1)

print("Dataset Shape :",temperature.shape)

scaler=MinMaxScaler()

scaled=scaler.fit_transform(temperature)

joblib.dump(

    scaler,

    "../saved_models/lstm_scaler.pkl"

)

sequence_length=7

X=[]

y=[]

for i in range(sequence_length,len(scaled)):

    X.append(

        scaled[i-sequence_length:i]

    )

    y.append(

        scaled[i]

    )

X=np.array(X)

y=np.array(y)

print()

print("X Shape :",X.shape)

print("Y Shape :",y.shape)

split=int(len(X)*0.8)

X_train=X[:split]

X_test=X[split:]

y_train=y[:split]

y_test=y[split:]

print()

print("Training :",len(X_train))

print("Testing :",len(X_test))

model=Sequential()

model.add(

    LSTM(

        64,

        return_sequences=True,

        input_shape=(7,1)

    )

)

model.add(

    Dropout(0.2)

)

model.add(

    LSTM(

        32

    )

)

model.add(

    Dropout(0.2)

)

model.add(

    Dense(

        16,

        activation="relu"

    )

)

model.add(

    Dense(

        1

    )

)

model.summary()

model.compile(

    optimizer="adam",

    loss="mse",

    metrics=["mae"]

)

early=EarlyStopping(

    monitor="val_loss",

    patience=10,

    restore_best_weights=True

)

history=model.fit(

    X_train,

    y_train,

    epochs=100,

    batch_size=16,

    validation_split=0.2,

    callbacks=[early],

    verbose=1

)

model.save(

    "../saved_models/lstm_weather.keras"

)

print()

print("Model Saved")
prediction=model.predict(X_test)

prediction=scaler.inverse_transform(prediction)

actual=scaler.inverse_transform(y_test)

mae=mean_absolute_error(

    actual,

    prediction

)

mse=mean_squared_error(

    actual,

    prediction

)

rmse=np.sqrt(mse)

r2=r2_score(

    actual,

    prediction

)

print()

print("="*50)

print("LSTM RESULTS")

print("="*50)

print("MAE :",round(mae,3))

print("RMSE :",round(rmse,3))

print("R2 :",round(r2,3))

plt.figure(figsize=(10,5))

plt.plot(

    history.history["loss"],

    label="Train"

)

plt.plot(

    history.history["val_loss"],

    label="Validation"

)

plt.legend()

plt.title("Loss Curve")

plt.savefig(

    "../results/lstm_loss.png"

)

plt.close()

plt.figure(figsize=(14,6))

plt.plot(

    actual,

    label="Actual"

)

plt.plot(

    prediction,

    label="Predicted"

)

plt.legend()

plt.title("LSTM Prediction")

plt.savefig(

    "../results/lstm_prediction.png"

)

plt.close()

print()

print("Graphs Saved")
