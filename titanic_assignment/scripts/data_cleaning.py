import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("../data/train.csv")

# -------------------------------
# Missing Value Handling
# -------------------------------

# Fill Age with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill Embarked with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Fill Cabin with 'Unknown'
df["Cabin"] = df["Cabin"].fillna("Unknown")

# -------------------------------
# Outlier Handling
# -------------------------------

# Cap Fare outliers at 99th percentile
fare_upper = df["Fare"].quantile(0.99)
df["Fare"] = df["Fare"].clip(upper=fare_upper)

# -------------------------------
# Data Consistency
# -------------------------------

# Standardize Sex values
df["Sex"] = df["Sex"].str.lower()

# Remove duplicates
df.drop_duplicates(inplace=True)

# -------------------------------
# Save Cleaned Dataset
# -------------------------------

df.to_csv("../data/train_cleaned.csv", index=False)

print("Data cleaning completed successfully.")
print("Cleaned dataset saved as train_cleaned.csv")