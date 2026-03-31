import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb

print("Loading test data with forecasts...")
df = pd.read_csv("data/test_with_forecast.csv")
df["Date"] = pd.to_datetime(df["Date"])

# Assuming test set has actual Weekly_Sales and Forecast
actual = df["Weekly_Sales"].dropna()
predicted = df["Forecast"].dropna()

if len(actual) > 0 and len(predicted) > 0:
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)
    
    print(f"Model Evaluation on Test Set:")
     print(f"MAE: {mae:,.2f}")
    print(f"RMSE: {rmse:,.2f}")
    print(f"R² Score: {r2:.4f}")
    print(f"Test Set Size: {len(actual)} samples")
    
    # Additional metrics
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    print(f"MAPE: {mape:.2f}%")
else:
    print("No actual Weekly_Sales found in test data for evaluation.")
