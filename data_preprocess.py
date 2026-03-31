import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

print("Creating processed dataset...")

# Load data
train = pd.read_csv("train.csv/train.csv")
features = pd.read_csv("features.csv/features.csv")
stores = pd.read_csv("data/stores.csv")

print("train shape:", train.shape)
print("features shape:", features.shape)
print("stores shape:", stores.shape)

# Merge
df = train.merge(features, on=["Store", "Date"], how="left")
df = df.merge(stores, on="Store", how="left")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)

def engineer_features(df):
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Week"] = df["Date"].dt.isocalendar().week
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    if 'IsHoliday' in df.columns:
        df['IsHoliday'] = df['IsHoliday'].fillna('FALSE').map({'FALSE': 0, 'TRUE': 1}).astype(int)
    else:
        df['IsHoliday'] = 0
    df["Lag1"] = df.groupby(["Store", "Dept"])["Weekly_Sales"].shift(1)
    df["Lag2"] = df.groupby(["Store", "Dept"])["Weekly_Sales"].shift(2)
    df["Rolling7"] = df.groupby(["Store", "Dept"])["Weekly_Sales"].transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    )
    if "Type" in df.columns:
        df["Type_Enc"] = LabelEncoder().fit_transform(df["Type"])
    cols = ["Temperature", "Fuel_Price", "CPI", "Unemployment",
            "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5",
            "Lag1", "Lag2", "Rolling7"]
    df[cols] = df[cols].fillna(df[cols].median())
    return df

df = engineer_features(df)

# Save
df.to_csv("data/processed_df.csv", index=False)
print("Processed df saved, shape:", df.shape)
