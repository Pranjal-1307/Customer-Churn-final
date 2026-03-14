# utils/feature_selection.py

import numpy as np
import joblib
import os
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def get_feature_names(preprocessor):
    """Extract feature names from the fitted preprocessor."""
    num_features = list(preprocessor.transformers_[0][2])
    cat_features = list(preprocessor.transformers_[1][1].named_steps['encoder'].get_feature_names_out())
    return num_features + cat_features


def select_features_logreg(X, y, feature_names, top_n=15):
    """Logistic Regression — rank features by absolute coefficient magnitude."""
    print("\n📊 Logistic Regression (|Coefficient|) selection")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X, y)
    coefs = np.abs(model.coef_[0])
    sorted_idx = np.argsort(coefs)[::-1][:top_n]
    top_features = [feature_names[i] for i in sorted_idx]
    print(f"   Top {top_n} features by |coefficient|:")
    for i, (feat, idx) in enumerate(zip(top_features, sorted_idx)):
        print(f"   {i+1:2d}. {feat:<35s} ({coefs[idx]:.4f})")
    return top_features


def select_features_rf(X, y, feature_names, top_n=15):
    """Random Forest — rank features by Gini impurity-based importance."""
    print("\n🌳 Random Forest (Gini Importance) selection")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in sorted_idx]
    print(f"   Top {top_n} features by Gini importance:")
    for i, (feat, idx) in enumerate(zip(top_features, sorted_idx)):
        print(f"   {i+1:2d}. {feat:<35s} ({importances[idx]:.4f})")
    return top_features


def select_features_xgb(X, y, feature_names, top_n=15):
    """XGBoost — rank features by gain-based importance."""
    print("\n⚡ XGBoost (Gain Importance) selection")
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    model.fit(X, y)
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in sorted_idx]
    print(f"   Top {top_n} features by gain importance:")
    for i, (feat, idx) in enumerate(zip(top_features, sorted_idx)):
        print(f"   {i+1:2d}. {feat:<35s} ({importances[idx]:.4f})")
    return top_features


def run_selection(dataset, top_n=15):
    """Run all 3 feature selection methods and save results."""
    print(f"\n{'='*60}")
    print(f"  FEATURE SELECTION — {dataset.upper()}")
    print(f"{'='*60}")

    base_path = f"data/processed_{dataset}"
    X = np.load(os.path.join(base_path, 'X_train.npy'), allow_pickle=True)
    y = np.load(os.path.join(base_path, 'y_train.npy'), allow_pickle=True)
    preprocessor = joblib.load(os.path.join(base_path, 'preprocessor.pkl'))

    feature_names = get_feature_names(preprocessor)
    print(f"\n📋 Total features: {len(feature_names)}")
    print(f"   Training samples: {X.shape[0]:,}")

    # Run all 3 methods
    logreg_feats = select_features_logreg(X, y, feature_names, top_n)
    rf_feats = select_features_rf(X, y, feature_names, top_n)
    xgb_feats = select_features_xgb(X, y, feature_names, top_n)

    # Find common features across all methods
    common_all = set(logreg_feats) & set(rf_feats) & set(xgb_feats)
    common_any_two = (set(logreg_feats) & set(rf_feats)) | \
                     (set(rf_feats) & set(xgb_feats)) | \
                     (set(logreg_feats) & set(xgb_feats))
    print(f"\n🔗 Feature overlap:")
    print(f"   Common across ALL 3 methods: {len(common_all)}")
    print(f"   Common in at least 2 methods: {len(common_any_two)}")
    if common_all:
        print(f"   Features: {sorted(common_all)}")

    # Save results
    df_out = pd.DataFrame({
        "LogReg_Top": pd.Series(logreg_feats),
        "RF_Top": pd.Series(rf_feats),
        "XGB_Top": pd.Series(xgb_feats)
    })

    output_path = f"models/{dataset}/top_features.csv"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_out.to_csv(output_path, index=False)
    print(f"\n✅ Saved top features to {output_path}")


if __name__ == '__main__':
    run_selection('telco')
    run_selection('cell')
