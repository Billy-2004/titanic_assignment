import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier

# Load engineered dataset
df = pd.read_csv("../data/train_engineered.csv")

# -------------------------------
# Remove unnecessary text columns
# -------------------------------

columns_to_drop = ["Name", "Ticket", "Cabin"]

for col in columns_to_drop:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)

# -------------------------------
# Correlation Analysis
# -------------------------------

plt.figure(figsize=(12, 8))
corr = df.select_dtypes(include=["number"]).corr()

sns.heatmap(corr, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# -------------------------------
# Feature Importance using Random Forest
# -------------------------------

X = df.drop("Survived", axis=1)
y = df["Survived"]

model = RandomForestClassifier(random_state=42)
model.fit(X, y)

importances = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nFeature Importance Ranking:\n")
print(importances)

# Plot Feature Importance
plt.figure(figsize=(10, 6))
importances.head(15).plot(kind="bar")
plt.title("Top Feature Importances")
plt.show()

print("\nFeature selection completed successfully.")