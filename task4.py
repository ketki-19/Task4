# ==============================
# Adult Income Dataset Preprocessing
# ==============================

import pandas as pd
from sklearn.preprocessing import StandardScaler

# ------------------------------
# 1. Load Dataset
# ------------------------------
columns = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week",
    "native_country", "income"
]

df = pd.read_csv("adult.csv", header=None, names=columns)

print("Dataset Loaded Successfully")
print(df.head())

# ------------------------------
# 2. Identify Numerical & Categorical Features
# ------------------------------
numerical_features = df.select_dtypes(include=["int64", "float64"]).columns
categorical_features = df.select_dtypes(include=["object"]).columns

print("\nNumerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)

# ------------------------------
# 3. Label Encoding (Ordered Feature)
# ------------------------------
education_order = {
    'Preschool': 0,
    '1st-4th': 1,
    '5th-6th': 2,
    '7th-8th': 3,
    '9th': 4,
    '10th': 5,
    '11th': 6,
    '12th': 7,
    'HS-grad': 8,
    'Some-college': 9,
    'Assoc-voc': 10,
    'Assoc-acdm': 11,
    'Bachelors': 12,
    'Masters': 13,
    'Prof-school': 14,
    'Doctorate': 15
}

df['education'] = df['education'].map(education_order)

print("\nLabel Encoding Applied to 'education'")

# ------------------------------
# 4. One-Hot Encoding (Unordered Features)
# ------------------------------
df_encoded = pd.get_dummies(
    df,
    columns=[
        'workclass', 'marital_status', 'occupation',
        'relationship', 'race', 'sex',
        'native_country', 'income'
    ],
    drop_first=True
)

print("One-Hot Encoding Completed")

# ------------------------------
# 5. Scaling Numerical Features
# ------------------------------
scaler = StandardScaler()
df_encoded[numerical_features] = scaler.fit_transform(
    df_encoded[numerical_features]
)

print("Numerical Features Scaled using StandardScaler")

# ------------------------------
# 6. Compare Before vs After Scaling
# ------------------------------
print("\nBefore Scaling:")
print(df[numerical_features].describe())

print("\nAfter Scaling:")
print(df_encoded[numerical_features].describe())

# ------------------------------
# 7. Save Processed Dataset
# ------------------------------
df_encoded.to_csv("adult_income_processed.csv", index=False)

print("\nProcessed dataset saved as 'adult_income_processed.csv'")

# ------------------------------
# Model Readiness Confirmation
# ------------------------------
print("\nFinal Dataset Shape:", df_encoded.shape)
print("Dataset is MODEL-READY 🚀")
