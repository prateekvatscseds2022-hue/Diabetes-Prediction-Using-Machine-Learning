import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 

# Load Dataset

df=pd.read_csv("diabetes.csv")

print(df.head())

# Dataset Shape

print("Dataset Shape:",df.shape)

# Column names

print("\nColumn Names:")
print(df.columns.tolist())

# Datset information

print("\nDataset Information:")
df.info()

# Statistical Summary

print("\nStatistical Summary")
print(df.describe())

# Check duplicate
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Analyze zero values

columns_to_check=["plas","pres","skin","insu","mass"]

print("\n Zero Value Analysis:")


for col in columns_to_check:
    print(col,":",(df[col]==0).sum())


# Check Target distribution

print("\nDiabetes Outcome Distribution:")
print(df["Outcome"].value_counts())

# Create a chart

sns.countplot(data=df,x="Outcome")
plt.title("Diabetes Outcome Distribution")

plt.xlabel("Outcome")
plt.ylabel("Number Of Patients")

plt.show()

