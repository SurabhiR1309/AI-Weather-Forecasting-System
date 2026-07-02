# 🌦️ AI-Based Weather Forecasting System using Machine Learning & LSTM

## Overview

The AI-Based Weather Forecasting System is an end-to-end machine learning project that predicts future weather conditions using historical meteorological data. The project combines traditional machine learning algorithms with deep learning (LSTM) to forecast weather parameters and evaluate model performance.

The system performs data preprocessing, feature engineering, model training, hyperparameter tuning, evaluation, visualization, and weather prediction through a Flask web application.

---

# Features

* Historical weather dataset generation
* Data preprocessing and cleaning
* Feature engineering with lag and rolling features
* Weather forecasting using multiple ML algorithms
* Deep Learning forecasting using LSTM
* Hyperparameter tuning
* Model comparison
* Automatic evaluation metrics
* Graph generation
* Flask-based prediction application
* Seven-day weather forecasting
* Model serialization using Joblib

---

# Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* TensorFlow / Keras
* XGBoost
* LightGBM
* Matplotlib
* Flask
* Joblib

---

# Project Structure

```
WeatherForecastML/
│
├── data/
│   ├── generate_dataset.py
│   ├── weather.csv
│   ├── cleaned_weather.csv
│   └── final_weather.csv
│
├── preprocessing/
│   ├── clean.py
│   └── feature_engineering.py
│
├── models/
│   ├── train_models.py
│   ├── evaluate.py
│   ├── predict.py
│   └── hyperparameter_tuning.py
│
├── deep_learning/
│   ├── train_lstm.py
│   └── forecast.py
│
├── saved_models/
│
├── results/
│
├── templates/
│
├── static/
│
├── app.py
├── requirements.txt
└── README.md
```

---

# Machine Learning Models

The following regression models are trained and compared:

* Linear Regression
* Decision Tree Regressor
* Random Forest Regressor
* Gradient Boosting Regressor
* Extra Trees Regressor
* AdaBoost Regressor
* XGBoost Regressor
* LightGBM Regressor
* Long Short-Term Memory (LSTM)

The best-performing model is automatically selected and saved.

---

# Feature Engineering

The project generates multiple engineered features including:

* Temperature Lag (1, 2, and 3 days)
* Humidity Lag
* Rainfall Lag
* Seven-Day Rolling Average
* Thirty-Day Rolling Average
* Temperature Difference
* Pressure Difference
* Wind Category
* Month Encoding
* Day Encoding
* Cyclic Features
* Weekend Indicator

---

# Evaluation Metrics

The trained models are evaluated using:

* Mean Absolute Error (MAE)
* Mean Squared Error (MSE)
* Root Mean Squared Error (RMSE)
* R² Score

---

# Visualizations

The system automatically generates:

* Actual vs Predicted Plot
* Residual Plot
* Feature Importance Plot
* Correlation Heatmap
* Error Distribution Plot
* Prediction Scatter Plot
* LSTM Loss Curve
* LSTM Prediction Plot

---

# Installation

Clone the repository:

```bash
git clone <repository-url>
cd WeatherForecastML
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Execution Steps

### Generate Dataset

```bash
cd data
python generate_dataset.py
```

### Data Cleaning

```bash
cd ../preprocessing
python clean.py
```

### Feature Engineering

```bash
python feature_engineering.py
```

### Train Machine Learning Models

```bash
cd ../models
python train_models.py
```

### Evaluate Models

```bash
python evaluate.py
```

### Hyperparameter Tuning

```bash
python hyperparameter_tuning.py
```

### Train LSTM Model

```bash
cd ../deep_learning
python train_lstm.py
```

### Forecast Future Weather

```bash
python forecast.py
```

### Manual Prediction

```bash
cd ../models
python predict.py
```

### Run Flask Application

```bash
cd ..
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

# Dataset

The project currently uses a synthetic weather dataset containing daily records for:

* Date
* Temperature
* Humidity
* Pressure
* Wind Speed
* Cloud Cover
* Visibility
* Dew Point
* Rainfall
* Weather Condition

The dataset can easily be replaced with real-world historical weather data from sources such as NOAA, IMD, or OpenWeather.

---

# Outputs

The project automatically generates:

* Trained Machine Learning Models
* Trained LSTM Model
* Evaluation Graphs
* Weather Forecast CSV
* Prediction Results
* Flask Prediction Interface

---

# Future Enhancements

* Real-time weather API integration
* Multi-city weather prediction
* Multi-output forecasting
* Weather alert generation
* Interactive dashboard
* Docker deployment
* Cloud deployment
* SHAP explainability
* Automated report generation

---

# Learning Outcomes

Through this project, the following concepts were implemented:

* Data preprocessing
* Feature engineering
* Supervised Machine Learning
* Deep Learning with LSTM
* Model comparison
* Hyperparameter tuning
* Model evaluation
* Time-series forecasting
* Model deployment using Flask

---