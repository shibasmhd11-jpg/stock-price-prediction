# ================================
# Stock Price Prediction Project
# ================================

# 1. Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------
# 2. Load the Dataset
# --------------------------------
df = pd.read_csv("dataset/all_stocks_5yr.csv")

print("Dataset Loaded Successfully")
print(df.head())
print(df.info())

# --------------------------------
# 3. Select One Stock (Apple - AAPL)
# --------------------------------
stock_df = df[df['Name'] == 'AAPL']
stock_df = stock_df.sort_values('date')

print("\nSelected Stock Data:")
print(stock_df.head())

# --------------------------------
# 4. Feature Selection
# --------------------------------
X = stock_df[['open', 'high', 'low', 'volume']]
y = stock_df['close']

# --------------------------------
# 5. Train-Test Split
# --------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining and Testing Data Split Completed")

# --------------------------------
# 6. Train the Model (Linear Regression)
# --------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel Training Completed")

# --------------------------------
# 7. Make Predictions
# --------------------------------
y_pred = model.predict(X_test)

# --------------------------------
# 8. Model Evaluation
# --------------------------------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("\nModel Evaluation Metrics:")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)

# --------------------------------
# 9. Visualization
# --------------------------------
plt.figure(figsize=(12, 6))
plt.plot(y_test.values[:100], label='Actual Close Price', color='blue')
plt.plot(y_pred[:100], label='Predicted Close Price', color='red')
plt.title("Stock Price Prediction using Linear Regression")
plt.xlabel("Days")
plt.ylabel("Stock Close Price")
plt.legend()
plt.grid(True)
plt.show()

# --------------------------------
# 10. Predict Future Price (Sample Input)
# --------------------------------
sample_data = pd.DataFrame({
    'open': [150],
    'high': [155],
    'low': [148],
    'volume': [50000000]
})

future_price = model.predict(sample_data)
print("\nPredicted Future Closing Price:", future_price[0])
