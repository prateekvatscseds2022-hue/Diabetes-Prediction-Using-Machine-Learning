import pandas as pd
from sklearn.datasets import fetch_openml
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


df=pd.read_csv("diabetes.csv")
print(df.head())
# Import Pima Diabetes Dataset
diabetes = fetch_openml(data_id=37, as_frame=True)

# Create DataFrame
df = diabetes.frame.copy()

# Rename target column
df.rename(columns={"class": "Outcome"}, inplace=True)

# Convert target into numeric values
df["Outcome"] = df["Outcome"].map({
    "tested_negative": 0,
    "tested_positive": 1
})
df["Outcome"]=df["Outcome"].astype(int)

print(df["Outcome"].dtype)
print(df["Outcome"].value_counts())
print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())


print("\nDataset saved successfully!")


# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate

print("\nDuplicate Values:")
print(df.duplicated().sum())


# Check Columns
columns_to_check=["plas","pres","skin","insu","mass"]

for col in columns_to_check:
    print(col,":",(df[col]==0).sum())


plt.figure(figsize=(10,7))

sns.heatmap(df.corr(numeric_only=True),annot=True,cmap="coolwarm")

plt.title("Diabetes Dataset Correlation Heatmap")

plt.show()