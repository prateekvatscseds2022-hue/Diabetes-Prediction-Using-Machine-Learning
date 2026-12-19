import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline 
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
# Load the dataset
df=pd.read_csv("diabetes.csv")
print("Original Dataset: ")
print(df.head())

X=df.drop("Outcome",axis=1)
y=df["Outcome"]

print("Features Shape:",X.shape)
print("Target Shape",y.shape)

zero_columns=["plas","pres","skin","insu","mass"]

X[zero_columns]=X[zero_columns].replace(0,np.nan)

print("Missing Values after zero replacement:")
print(X.isnull().sum())


# Split the dataset
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

print("Training Data:",X_train.shape)
print("Testing Data:",X_test.shape)


# Handle Missing values

imputer=SimpleImputer(strategy="median")

X_train=imputer.fit_transform(X_train)
X_test=imputer.transform(X_test)

# Feature Scaling

scaler=StandardScaler()

X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)


# Verifying Preprocessing

print("\nFinal Training Shape:",X_train.shape)
print("Final Testing Shape:",X_test.shape)

print("\nMissing Values in Training:",np.isnan(X_train).sum())

print("\nMissing Values in Testing:",np.isnan(X_test).sum())

print("\nPreprocessing Completed Successfully")


# 