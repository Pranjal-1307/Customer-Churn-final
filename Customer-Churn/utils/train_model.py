# utils/train_model.py

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)


def get_feature_names(preprocessor):
    """Extract feature names from the fitted preprocessor."""
    num_features = list(preprocessor.transformers_[0][2])
    cat_features = list(preprocessor.transformers_[1][1].named_steps['encoder'].get_feature_names_out())
    return num_features + cat_features


def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate a model with full metrics, confusion matrix, and classification report."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    # Core metrics
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC AUC': roc_auc_score(y_test, y_proba) if y_proba is not None else None
    }

    # Confusion matrix breakdown
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) * 100
    sensitivity = tp / (tp + fn) * 100

    print(f"\n{'─'*50}")
    print(f"  🔹 {model_name}")
    print(f"{'─'*50}")

    # Print metrics
    for metric, value in metrics.items():
        if value is not None:
            print(f"   {metric:12}: {value:.4f}")
        else:
            print(f"   {metric:12}: Not Available")

    # Print confusion matrix
    print(f"\n   Confusion Matrix:")
    print(f"   ┌─────────────┬───────────┬──────────┐")
    print(f"   │             │ Pred: No  │ Pred: Yes│")
    print(f"   ├─────────────┼───────────┼──────────┤")
    print(f"   │ Actual: No  │   {tn:>5d}   │  {fp:>5d}   │")
    print(f"   │ Actual: Yes │   {fn:>5d}   │  {tp:>5d}   │")
    print(f"   └─────────────┴───────────┴──────────┘")
    print(f"   Specificity: {specificity:.1f}% | Sensitivity: {sensitivity:.1f}%")

    # Classification report
    print(f"\n   Classification Report:")
    report = classification_report(y_test, y_pred,
                                   target_names=['Not Churned', 'Churned'])
    print(report)

    return metrics


def print_feature_importance(model, model_name, feature_names, top_n=15):
    """Print feature importance for a model."""
    if model_name == 'Logistic Regression':
        importances = np.abs(model.coef_[0])
        method = "|Coefficient|"
    elif model_name == 'Random Forest':
        importances = model.feature_importances_
        method = "Gini Importance"
    elif model_name == 'XGBoost':
        importances = model.feature_importances_
        method = "Gain Importance"
    else:
        return

    sorted_idx = np.argsort(importances)[::-1][:top_n]
    print(f"\n   📊 {model_name} — Top {top_n} Features ({method}):")
    for i, idx in enumerate(sorted_idx):
        print(f"      {i+1:2d}. {feature_names[idx]:<35s} ({importances[idx]:.4f})")


def train_models(dataset_name):
    """Train all 3 models, evaluate, and save with full reporting."""
    print(f"\n{'='*60}")
    print(f"  MODEL TRAINING & EVALUATION — {dataset_name.upper()}")
    print(f"{'='*60}")

    # Load data
    data_dir = f"data/processed_{dataset_name}"
    X_train = np.load(os.path.join(data_dir, 'X_train.npy'), allow_pickle=True)
    X_test = np.load(os.path.join(data_dir, 'X_test.npy'), allow_pickle=True)
    y_train = np.load(os.path.join(data_dir, 'y_train.npy'), allow_pickle=True)
    y_test = np.load(os.path.join(data_dir, 'y_test.npy'), allow_pickle=True)

    print(f"\n📥 Data loaded:")
    print(f"   Train: {X_train.shape[0]:,} samples, {X_train.shape[1]} features")
    print(f"   Test:  {X_test.shape[0]:,} samples")
    print(f"   Test churn rate: {y_test.mean()*100:.1f}%")

    model_dir = f"models/{dataset_name}"
    os.makedirs(model_dir, exist_ok=True)

    # Load preprocessor for feature names
    preprocessor = joblib.load(os.path.join(data_dir, 'preprocessor.pkl'))
    feature_names = get_feature_names(preprocessor)

    # Define models
    model_configs = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }

    file_map = {
        'Logistic Regression': 'logreg.pkl',
        'Random Forest': 'rf.pkl',
        'XGBoost': 'xgb.pkl'
    }

    results = {}

    # Train, evaluate, and save each model
    for name, model in model_configs.items():
        print(f"\n🚀 Training {name}...")
        model.fit(X_train, y_train)

        # Save model
        model_path = os.path.join(model_dir, file_map[name])
        joblib.dump(model, model_path)
        print(f"   💾 Saved to {model_path}")

        # Evaluate
        results[name] = evaluate_model(model, X_test, y_test, name)

        # Feature importance
        print_feature_importance(model, name, feature_names)

    # Summary comparison table
    print(f"\n{'='*60}")
    print(f"  📊 FINAL MODEL COMPARISON — {dataset_name.upper()}")
    print(f"{'='*60}")
    results_df = pd.DataFrame(results).T
    results_df = results_df.round(4)
    print(f"\n{results_df.to_string()}")

    # Best model
    best_f1 = results_df['F1-Score'].idxmax()
    best_auc = results_df['ROC AUC'].idxmax()
    print(f"\n🏆 Best by F1-Score: {best_f1} ({results_df.loc[best_f1, 'F1-Score']:.4f})")
    print(f"🏆 Best by ROC AUC:  {best_auc} ({results_df.loc[best_auc, 'ROC AUC']:.4f})")


if __name__ == '__main__':
    train_models('telco')
    train_models('cell')
