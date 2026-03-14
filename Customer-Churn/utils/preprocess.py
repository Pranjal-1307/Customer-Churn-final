# utils/preprocess.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os


def preprocess_telco(input_path='data/telco.csv', output_dir='data/processed_telco'):
    """Load, clean, and preprocess the IBM Telco Customer Churn dataset."""
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 60)
    print("  TELCO DATASET PREPROCESSING")
    print("=" * 60)

    # Step 1: Load raw data
    df = pd.read_csv(input_path)
    print(f"\n📥 Loaded dataset: {input_path}")
    print(f"   Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # Step 2: Clean column names
    df.columns = df.columns.str.strip()

    # Step 3: Check for duplicates
    duplicates = df.duplicated().sum()
    id_duplicates = df['customerID'].duplicated().sum()
    print(f"\n🔍 Duplicate rows: {duplicates}")
    print(f"   Duplicate customer IDs: {id_duplicates}")

    # Step 4: Drop identifier column
    df.drop(['customerID'], axis=1, inplace=True)

    # Step 5: Handle TotalCharges (blank strings → NaN → 0)
    blank_tc = (df['TotalCharges'] == ' ').sum()
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    nan_tc = df['TotalCharges'].isna().sum()
    df['TotalCharges'].fillna(0, inplace=True)
    print(f"\n🔧 TotalCharges cleanup:")
    print(f"   Blank strings found: {blank_tc}")
    print(f"   NaN after conversion: {nan_tc}")
    print(f"   Filled with 0 (new customers)")

    # Step 6: Check missing values
    missing = df.isnull().sum()
    total_missing = missing.sum()
    print(f"\n📊 Missing values: {total_missing}")
    if total_missing > 0:
        missing_cols = missing[missing > 0]
        for col, count in missing_cols.items():
            print(f"   {col}: {count} ({count/len(df)*100:.1f}%)")

    # Step 7: Encode target variable
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    churn_counts = df['Churn'].value_counts()
    churn_rate = df['Churn'].mean() * 100
    print(f"\n🎯 Target variable (Churn):")
    print(f"   Not Churned (0): {churn_counts[0]:,} ({100-churn_rate:.1f}%)")
    print(f"   Churned (1):     {churn_counts[1]:,} ({churn_rate:.1f}%)")
    print(f"   Imbalance Ratio: {churn_counts[0]/churn_counts[1]:.2f}:1")

    # Step 8: Identify column types
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    cat_cols = X.select_dtypes(include='object').columns.tolist()
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    print(f"\n📋 Feature types:")
    print(f"   Numerical ({len(num_cols)}): {num_cols}")
    print(f"   Categorical ({len(cat_cols)}): {cat_cols}")

    # Step 9: Build preprocessing pipeline
    numeric_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_pipe, num_cols),
        ('cat', categorical_pipe, cat_cols)
    ])

    X_processed = preprocessor.fit_transform(X)
    print(f"\n⚙️ Preprocessed feature matrix: {X_processed.shape}")

    # Step 10: Train-test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y)
    print(f"   Train set: {X_train.shape[0]:,} samples")
    print(f"   Test set:  {X_test.shape[0]:,} samples")

    # Step 11: Save artifacts
    joblib.dump(preprocessor, os.path.join(output_dir, 'preprocessor.pkl'))
    np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(output_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(output_dir, 'y_test.npy'), y_test)

    print(f"\n✅ Telco preprocessing complete! Files saved to {output_dir}/")


def preprocess_cell2cell(input_path='data/cell2cell.csv', output_dir='data/processed_cell'):
    """Load, clean, and preprocess the Cell2Cell Customer Churn dataset."""
    os.makedirs(output_dir, exist_ok=True)
    print("\n" + "=" * 60)
    print("  CELL2CELL DATASET PREPROCESSING")
    print("=" * 60)

    # Step 1: Load raw data
    df = pd.read_csv(input_path)
    print(f"\n📥 Loaded dataset: {input_path}")
    print(f"   Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # Step 2: Clean column names
    df.columns = df.columns.str.strip()

    # Step 3: Check for duplicates
    duplicates = df.duplicated().sum()
    print(f"\n🔍 Duplicate rows: {duplicates}")
    if 'CustomerID' in df.columns:
        id_dup = df['CustomerID'].duplicated().sum()
        print(f"   Duplicate CustomerIDs: {id_dup}")

    # Step 4: Encode target variable
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    churn_counts = df['Churn'].value_counts()
    churn_rate = df['Churn'].mean() * 100
    print(f"\n🎯 Target variable (Churn):")
    print(f"   Not Churned (0): {churn_counts[0]:,} ({100-churn_rate:.1f}%)")
    print(f"   Churned (1):     {churn_counts[1]:,} ({churn_rate:.1f}%)")
    print(f"   Imbalance Ratio: {churn_counts[0]/churn_counts[1]:.2f}:1")

    # Step 5: Drop high-cardinality / identifier columns
    drop_cols = ['Phone', 'State', 'Area_Code', 'VMail_Message']
    existing_drop = [col for col in drop_cols if col in df.columns]
    df.drop(existing_drop, axis=1, inplace=True)
    print(f"\n🗑️ Dropped columns: {existing_drop}")

    # Step 6: Check missing values
    missing = df.isnull().sum()
    total_missing = missing.sum()
    cols_with_missing = missing[missing > 0].sort_values(ascending=False)
    print(f"\n📊 Missing values: {total_missing:,} total across {len(cols_with_missing)} columns")
    if len(cols_with_missing) > 0:
        print(f"   Overall: {total_missing/(df.shape[0]*df.shape[1])*100:.2f}%")
        for col, count in cols_with_missing.head(5).items():
            print(f"   {col}: {count:,} ({count/len(df)*100:.1f}%)")

    # Step 7: Identify column types
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    cat_cols = X.select_dtypes(include='object').columns.tolist()
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    print(f"\n📋 Feature types:")
    print(f"   Numerical ({len(num_cols)}): {num_cols[:10]}{'...' if len(num_cols) > 10 else ''}")
    print(f"   Categorical ({len(cat_cols)}): {cat_cols}")

    # Step 8: Build preprocessing pipeline
    numeric_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_pipe, num_cols),
        ('cat', categorical_pipe, cat_cols)
    ])

    X_processed = preprocessor.fit_transform(X)
    print(f"\n⚙️ Preprocessed feature matrix: {X_processed.shape}")

    # Step 9: Train-test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y)
    print(f"   Train set: {X_train.shape[0]:,} samples")
    print(f"   Test set:  {X_test.shape[0]:,} samples")

    # Step 10: Save artifacts
    joblib.dump(preprocessor, os.path.join(output_dir, 'preprocessor.pkl'))
    np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(output_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(output_dir, 'y_test.npy'), y_test)

    print(f"\n✅ Cell2Cell preprocessing complete! Files saved to {output_dir}/")


if __name__ == '__main__':
    preprocess_telco()
    preprocess_cell2cell()
