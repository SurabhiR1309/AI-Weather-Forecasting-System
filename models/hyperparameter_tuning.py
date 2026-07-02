import warnings
warnings.filterwarnings("ignore")

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

print("="*70)
print("HYPERPARAMETER TUNING")
print("="*70)

df=pd.read_csv("../data/final_weather.csv")

encoder=LabelEncoder()
df["WeatherCondition"]=encoder.fit_transform(df["WeatherCondition"])

features=[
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

X=df[features]
y=df["Target"]

X_train,X_test,y_train,y_test=train_test_split(
X,
y,
test_size=0.2,
random_state=42
)

scaler=StandardScaler()

X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

params={
"n_estimators":[100,200,300,500],
"max_depth":[5,10,15,20,None],
"min_samples_split":[2,5,10],
"min_samples_leaf":[1,2,4],
"max_features":["sqrt","log2"]
}

rf=RandomForestRegressor(random_state=42)

search=RandomizedSearchCV(
rf,
params,
n_iter=20,
cv=5,
scoring="r2",
random_state=42,
n_jobs=-1
)

search.fit(X_train,y_train)

best_model=search.best_estimator_

prediction=best_model.predict(X_test)

print("\nBest Parameters\n")
print(search.best_params_)

print("\nBest CV Score :",round(search.best_score_,3))

mae=mean_absolute_error(y_test,prediction)
rmse=mean_squared_error(y_test,prediction)**0.5
r2=r2_score(y_test,prediction)

print("\nMAE :",round(mae,3))
print("RMSE :",round(rmse,3))
print("R2 :",round(r2,3))

joblib.dump(
best_model,
"../saved_models/tuned_random_forest.pkl"
)

print("\nModel Saved Successfully")