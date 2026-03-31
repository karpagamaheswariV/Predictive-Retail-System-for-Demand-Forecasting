import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("---------- EDA & Preprocessing ----------")

# Load data
train   = pd.read_csv("data/train.csv")
features = pd.read_csv("data/features.csv")
stores   = pd.read_csv("data/stores.csv")

print("train shape:", train.shape)
print("features shape:", features.shape)
print("stores shape:", stores.shape)

# Merge
df = train.merge(features, on=["Store", "Date"], how="left")
df = df.merge(stores, on="Store", how="left")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)

# Basic EDA
plt.figure(figsize=(12, 4))
df.groupby("Date")["Weekly_Sales"].mean().plot()
plt.title("Average Weekly Sales over Time")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("Top 5 sales rows:")
print(df[["Store", "Dept", "Date", "Weekly_Sales"]].head())

print("Missing values:")
print(df.isnull().sum().loc[df.isnull().sum() > 0])
