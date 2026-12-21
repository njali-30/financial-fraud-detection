
"""
Credit Card Fraud Detection
Module: Model Training and Comparison
"""

import os
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)

from xgboost import XGBClassifier

from src.data_preprocessing import preprocess_pipeline
from src.feature_engineering import engineer_features


# Create folders if they do not exist
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)


def evaluate_model(name, model, X_test, y_test):

    probabilities = model.predict_proba(X_test)[:, 1]

    # Initial classification threshold
    predictions = (probabilities >= 0.50).astype(int)

    results = {
        "Model": name,
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "PR-AUC": average_precision_score(
            y_test, probabilities
        ),
        "ROC-AUC": roc_auc_score(
            y_test, probabilities
        ),
    }

    print(f"\n{name} Results")
    print("-" * 40)

    for metric, value in results.items():
        if metric != "Model":
            print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    return results


def train_models():

    print("\nStarting fraud detection model training...")

    # Load and split real dataset
    X_train, X_test, y_train, y_test = preprocess_pipeline()

    # Feature engineering
    X_train = engineer_features(X_train)
    X_test = engineer_features(X_test)

    print("\nTraining data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    # Calculate class imbalance ratio from training data only
    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()

    scale_pos_weight = negative_count / positive_count

    # Define models
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=42
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            tree_method="hist"
        )
    }

    all_results = []
    trained_models = {}

    # Train and evaluate each model
    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        results = evaluate_model(
            name,
            model,
            X_test,
            y_test
        )

        all_results.append(results)
        trained_models[name] = model

        # Save individual model
        filename = name.lower().replace(" ", "_")
        joblib.dump(
            model,
            f"models/{filename}.pkl"
        )

    # Compare model performance
    comparison = pd.DataFrame(all_results)

    comparison = comparison.sort_values(
        by="PR-AUC",
        ascending=False
    )

    comparison.to_csv(
        "reports/model_comparison.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print("=" * 70)
    print(comparison.to_string(index=False))

    # Select best model using PR-AUC
    best_model_name = comparison.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    # Save best model and its feature information
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_model_name,
            "features": X_train.columns.tolist(),
            "threshold": 0.50
        },
        "models/best_model.pkl"
    )

    print("\nBest model:", best_model_name)
    print("Best model saved to models/best_model.pkl")
    print("Comparison saved to reports/model_comparison.csv")


if __name__ == "__main__":
    train_models()
