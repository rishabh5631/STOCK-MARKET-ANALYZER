import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM

# download stock data
data = yf.download("AAPL", start="2015-01-01", end="2024-01-01")

data = data[['Close']]

scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data)

X = []
y = []

for i in range(4, len(scaled_data)):
    X.append(scaled_data[i-4:i])
    y.append(scaled_data[i])

X = np.array(X)
y = np.array(y)

model = Sequential()

model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1],1)))
model.add(LSTM(50))
model.add(Dense(1))

model.compile(optimizer="adam", loss="mean_squared_error")

model.fit(X,y,epochs=5,batch_size=32)

model.save("stock_dl_model.h5")

print("Model trained and saved!")