import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Load cleaned dataset
df = pd.read_csv("../data/train_cleaned.csv")

# -------------------------------
# Create Derived Features
# -------------------------------

# Family Size
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# Is Alone
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# Title Extraction
df["Title"] = df["Name"].str.extract(" ([A-Za-z]+)\.", expand=False)

# Deck Extraction
df["Deck"] = df["Cabin"].str[0]

# Age Groups
def age_group(age):
    if age < 13:
        return "Child"
    elif age < 20:
        return "Teen"
    elif age < 60:
        return "Adult"
    else:
        return "Senior"

df["AgeGroup"] = df["Age"].apply(age_group)

# Fare per person
df["FarePerPerson"] = df["Fare"] / df["FamilySize"]

# -------------------------------
# Feature Transformation
# -------------------------------

# Log transform Fare
df["Fare"] = np.log1p(df["Fare"])

# Scale numerical columns
scaler = StandardScaler()
df[["Age", "Fare"]] = scaler.fit_transform(df[["Age", "Fare"]])

# -------------------------------
# Categorical Encoding
# -------------------------------

df = pd.get_dummies(
    df,
    columns=["Sex", "Embarked", "Title", "Deck", "AgeGroup"],
    drop_first=True
)

# -------------------------------
# Save Engineered Dataset
# -------------------------------

df.to_csv("../data/train_engineered.csv", index=False)

print("Feature engineering completed successfully.")
print("Dataset saved as train_engineered.csv")