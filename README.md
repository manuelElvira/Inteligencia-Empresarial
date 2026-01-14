# ETL pipeline for Bank Customer Churn Dataset

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from joblib import dump

# 1. EXTRACT
df = pd.read_csv("data/raw/bank_churn.csv")
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Standardize target column
if "exited" in df.columns:
    df.rename(columns={"exited": "churn"}, inplace=True)

# Remove identifier columns if present
df.drop(columns=[c for c in ["rownumber", "customerid", "surname"] if c in df.columns],
        inplace=True, errors="ignore")

# Remove duplicates
df.drop_duplicates(inplace=True)

# 2. TRANSFORM
X = df.drop("churn", axis=1)
y = df["churn"].astype(int)

categorical_cols = X.select_dtypes(include="object").columns
numeric_cols = X.select_dtypes(include=np.number).columns

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

X_processed = preprocessor.fit_transform(X)

# 3. LOAD
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, random_state=42, stratify=y
)

# Save outputs
pd.DataFrame(X_processed.toarray() if hasattr(X_processed, "toarray") else X_processed)\
    .to_csv("data/processed/churn_model_ready.csv", index=False)

dump(preprocessor, "artifacts/preprocessor.joblib")

