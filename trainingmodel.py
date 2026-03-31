# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split
# import lightgbm as lgb
# from sklearn.metrics import mean_absolute_error, mean_squared_error

# print("---------- Training Model ----------")

# # Load (or reuse) merged df from eda_preprocessing
# df = pd.read_csv("data/processed_df.csv")
# df["Date"] = pd.to_datetime(df["Date"])

# def engineer_features(df):
#     df["Year"] = df["Date"].dt.year
#     df["Month"] = df["Date"].dt.month
#     df["Week"] = df["Date"].dt.isocalendar().week
#     df["DayOfWeek"] = df["Date"].dt.dayofweek

#     if "IsHoliday" in df.columns:
#         df["IsHoliday"] = df["IsHoliday"].astype(int)
#     else:
#         df["IsHoliday"] = 0

#     df["Lag1"] = df.groupby(["Store", "Dept"])["Weekly_Sales"].shift(1)
#     df["Lag2"] = df.groupby(["Store", "Dept"])["Weekly_Sales"].shift(2)
#     df["Rolling7"] = df.groupby(["Store", "Dept"])["Weekly_Sales"].transform(
#         lambda x: x.rolling(7, min_periods=1).mean()
#     )

#     if "Type" in df.columns:
#         df["Type_Enc"] = LabelEncoder().fit_transform(df["Type"])

#     cols = ["Temperature", "Fuel_Price", "CPI", "Unemployment",
#             "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5",
#             "Lag1", "Lag2", "Rolling7"]
#     df[cols] = df[cols].fillna(df[cols].median())

#     return df

# df = engineer_features(df)

# # Save processed df once (for inventory_alerts.py to use)
# df.to_csv("data/processed_df_for_training.csv", index=False)

# # Time‑series split
# df = df.sort_values("Date")
# cutoff = df["Date"].quantile(0.85)
# train_df = df[df["Date"] <= cutoff]
# test_df  = df[df["Date"] > cutoff]

# features_cols = [
#     "Store", "Dept", "Year", "Month", "Week", "DayOfWeek", "IsHoliday",
#     "Temperature", "Fuel_Price", "CPI", "Unemployment",
#     "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5",
#     "Size", "Type_Enc", "Lag1", "Lag2", "Rolling7"
# ]

# target_col = "Weekly_Sales"

# X_train = train_df[features_cols]
# y_train = train_df[target_col]

# X_test = test_df[features_cols]
# y_test = test_df[target_col]

# # LightGBM training
# train_data = lgb.Dataset(X_train, label=y_train)
# valid_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

# params = {
#     "objective": "regression",
#     "metric": "l1",
#     "boosting_type": "gbdt",
#     "num_leaves": 31,
#     "learning_rate": 0.05,
#     "verbose": -1
# }

# model = lgb.train(
#     params,
#     train_data,
#     valid_sets=[train_data, valid_data],
#     num_boost_round=100,
#     callbacks=[lgb.early_stopping(10)]
# )

# # Predict and save results
# y_pred = model.predict(X_test)

# mae = mean_absolute_error(y_test, y_pred)
# rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# print(f"MAE: {mae:,.2f}")
# print(f"RMSE: {rmse:,.2f}")

# # Save predictions for alerts
# test_df.loc[:, "Forecast"] = y_pred
# test_df["Date"] = pd.to_datetime(test_df["Date"])
# test_df.to_csv("data/test_with_forecast.csv", index=False)

# # Save the trained model
# model.save_model('data/sales_forecast_model.txt')
# print("Model saved to data/sales_forecast_model.txt")



import os
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import streamlit as st

def train_model():
    """Train the sales forecasting model. Callable from Streamlit or CLI."""
    print("---------- Training Model ----------")

    # Load data
    df = pd.read_csv("data/processed_df.csv")
    df["Date"] = pd.to_datetime(df["Date"])

# ---------------- Feature Engineering ----------------
def engineer_features(df):
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
    df["DayOfWeek"] = df["Date"].dt.dayofweek

    if "IsHoliday" in df.columns:
        df["IsHoliday"] = df["IsHoliday"].astype(int)
    else:
        df["IsHoliday"] = 0

    # Lag features
    df["Lag1"] = df.groupby(["Store", "Dept"])["Weekly_Sales"].shift(1)
    df["Lag2"] = df.groupby(["Store", "Dept"])["Weekly_Sales"].shift(2)

    # Rolling mean
    df["Rolling7"] = df.groupby(["Store", "Dept"])["Weekly_Sales"].transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    )

    # Encode categorical
    if "Type" in df.columns:
        df["Type_Enc"] = LabelEncoder().fit_transform(df["Type"])
    else:
        df["Type_Enc"] = 0

    # Fill missing values
    cols = [
        "Temperature", "Fuel_Price", "CPI", "Unemployment",
        "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5",
        "Lag1", "Lag2", "Rolling7"
    ]
    df[cols] = df[cols].fillna(df[cols].median())

    return df

df = engineer_features(df)

# Save processed data
df.to_csv("data/processed_df_for_training.csv", index=False)

# ---------------- Time-Series Split ----------------
df = df.sort_values("Date")
cutoff = df["Date"].quantile(0.85)

train_df = df[df["Date"] <= cutoff]
test_df  = df[df["Date"] > cutoff]

features_cols = [
    "Store", "Dept", "Year", "Month", "Week", "DayOfWeek", "IsHoliday",
    "Temperature", "Fuel_Price", "CPI", "Unemployment",
    "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5",
    "Size", "Type_Enc", "Lag1", "Lag2", "Rolling7"
]

target_col = "Weekly_Sales"

X_train = train_df[features_cols]
y_train = train_df[target_col]

X_test = test_df[features_cols]
y_test = test_df[target_col]

# ---------------- LightGBM Training ----------------
train_data = lgb.Dataset(X_train, label=y_train)
valid_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

params = {
    "objective": "regression",
    "metric": "l1",
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "verbose": -1
}

model = lgb.train(
    params,
    train_data,
    valid_sets=[train_data, valid_data],
    num_boost_round=100,
    callbacks=[lgb.early_stopping(10)]
)

# ---------------- Prediction ----------------
y_pred = model.predict(X_test)

# ---------------- Evaluation Metrics ----------------
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
accuracy = r2 * 100

print("\n Model Performance:")
print(f"MAE: {mae:,.2f}")
print(f"RMSE: {rmse:,.2f}")
print(f"R2 Score: {r2:.4f}")
print(f"Model Accuracy: {accuracy:.2f}%")

# ---------------- Save Metrics ----------------
with open("data/model_metrics.txt", "w") as f:
    f.write(f"MAE: {mae:.2f}\n")
    f.write(f"RMSE: {rmse:.2f}\n")
    f.write(f"R2 Score: {r2:.4f}\n")
    f.write(f"Accuracy: {accuracy:.2f}%\n")

# ---------------- Save Predictions ----------------
test_df.loc[:, "Forecast"] = y_pred
test_df["Date"] = pd.to_datetime(test_df["Date"])
test_df.to_csv("data/test_with_forecast.csv", index=False)

# ---------------- Save Model ----------------
model.save_model('data/sales_forecast_model.txt')

print("\nModel saved to data/sales_forecast_model.txt")
print(" Predictions saved to data/test_with_forecast.csv")
print(" Metrics saved to data/model_metrics.txt")