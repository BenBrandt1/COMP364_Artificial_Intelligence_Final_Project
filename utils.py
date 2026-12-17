"""Shared data loading and preprocessing used by every model.

load_split() reads the cleaned CSV and returns one fixed stratified
train/test split (70/30, random_state=42), so all models are evaluated on
exactly the same test rows. make_preprocessor() one-hot encodes the
categorical columns and standardizes the numeric ones.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

TARGET = "default_payment_next_month"
CAT = ["SEX", "EDUCATION", "MARRIAGE"]

def load_split(path="data/COMP364_Data_Cleaned.csv"):
    credit_df = pd.read_csv(path)
    y = credit_df[TARGET]
    X = credit_df.drop(columns=[TARGET, "ID"])
    return train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

def make_preprocessor(X):
    num = [c for c in X.columns if c not in CAT]
    return ColumnTransformer([
        ("cat", "passthrough" if False else __import__("sklearn.preprocessing").preprocessing.OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", StandardScaler(), num),
    ])
