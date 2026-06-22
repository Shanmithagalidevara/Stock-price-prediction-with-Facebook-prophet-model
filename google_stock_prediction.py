import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pandas_datareader as web
import warnings

# Install fbprophet if not already installed
# pip install fbprophet

import fbprophet
from fbprophet import Prophet

# Load dataset
data = pd.read_csv("GOOG.csv")

# Display first few rows
print(data.head())

# Plot Google closing stock price
plt.style.use("fivethirtyeight")
plt.figure(figsize=(16, 8))
plt.title("Google Closing Stock Price")
plt.plot(data["Close"])
plt.xlabel("Date", fontsize=18)
plt.ylabel("Close Price USD ($)", fontsize=18)
plt.show()

# Prepare data for Prophet
data = data[["Date", "Close"]]
data = data.rename(columns={"Date": "ds", "Close": "y"})

print(data.head())

# Create and train Prophet model
m = Prophet(daily_seasonality=True)
m.fit(data)

# Create future dataframe and make predictions
future = m.make_future_dataframe(periods=365)
predictions = m.predict(future)

# Plot forecast
m.plot(predictions)
plt.title("Prediction of GOOGLE Stock Price")
plt.xlabel("Date")
plt.ylabel("Closing Stock Price")
plt.show()

# Plot forecast components
m.plot_components(predictions)
plt.show()
