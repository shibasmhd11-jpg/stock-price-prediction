import pandas as pd
import joblib
import os
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("dataset/all_stocks_5yr.csv")

# Select Apple stock
stock_df = df[df['Name'] == 'AAPL']
stock_df = stock_df.sort_values('date')

# Features & Target
X = stock_df[['open', 'high', 'low', 'volume']]
y = stock_df['close']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Create model folder if not exists
os.makedirs("model", exist_ok=True)

# Save model
joblib.dump(model, "model/stock_model.pkl")

print("✅ Model trained and saved successfully!")
