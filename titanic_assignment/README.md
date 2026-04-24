# Titanic Survival Prediction – Feature Engineering Assignment

## Overview

This project focuses on preparing the Titanic dataset for machine learning by performing:

- Data Cleaning
- Feature Engineering
- Feature Selection

The goal is to improve predictive performance for survival prediction using structured preprocessing techniques.

---

## Dataset

Dataset used:

**Titanic – Machine Learning from Disaster**

Files:

- `train.csv`
- `test.csv`

The `train.csv` file contains the target variable:

```text
Survived
```

where:

- 1 = Survived
- 0 = Did Not Survive

---

## Project Structure

```text
titanic_assignment/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── train_cleaned.csv
│   └── train_engineered.csv
│
├── notebooks/
│   └── Titanic_Feature_Engineering.ipynb
│
├── scripts/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   └── feature_selection.py
│
├── README.md
└── requirements.txt
```

---

## Part 1: Data Cleaning

### Tasks Performed

### Missing Value Handling

- `Age` → filled using median
- `Embarked` → filled using mode
- `Cabin` → missing values replaced with `"Unknown"`

### Outlier Handling

- Fare outliers were capped using the 99th percentile

### Data Consistency

- Standardized `Sex` values
- Removed duplicate records

### Output

```text
train_cleaned.csv
```

---

## Part 2: Feature Engineering

### New Features Created

- `FamilySize`
- `IsAlone`
- `Title`
- `Deck`
- `AgeGroup`
- `FarePerPerson`

### Transformations Applied

- One-hot encoding for categorical features
- Log transformation for `Fare`
- Standardization of numerical features

### Output

```text
train_engineered.csv
```

---

## Part 3: Feature Selection

### Methods Used

### Correlation Analysis

Used to identify redundant features and multicollinearity.

### Random Forest Feature Importance

Used to rank the most predictive features.

### Final Important Features

Examples:

- Fare
- Age
- Pclass
- FamilySize
- Sex
- Title

---

## Key Findings

### Important Observations

- Female passengers had a significantly higher survival rate
- Passengers in First Class had better survival chances
- Smaller family sizes often improved survival
- Fare and Age were strong predictive indicators

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

---

## Installation

Install required packages:

```bash
pip install -r requirements.txt
```

---

## How to Run

### Step 1

Open Jupyter Notebook:

```bash
jupyter notebook
```

### Step 2

Navigate to:

```text
notebooks/Titanic_Feature_Engineering.ipynb
```

### Step 3

Run all cells sequentially.

---

## Author

**Your Name**

Artificial Intelligence Assignment 2