
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)

from src.data_preprocessing import preprocess_pipeline
from src.feature_engineering import engineer_features


def evaluate_best_model():

    print("\nLoading best trained model...")

    saved_data = joblib.load("models/best_model.pkl")
    model = saved_data["model"]
    model_name = saved_data["model_name"]

    print("Model loaded:", model_name)

    # Prepare test data
    X_train, X_test, y_train, y_test = preprocess_pipeline()
    X_test = engineer_features(X_test)

    # Generate predictions
    probabilities = model.predict_proba(X_test)[:, 1]
    threshold = saved_data.get("threshold", 0.50)
    predictions = (probabilities >= threshold).astype(int)

    # Create output directory
    os.makedirs("reports/figures", exist_ok=True)

    # 1. Classification Report
    print("\nCLASSIFICATION REPORT")
    print("=" * 50)

    report = classification_report(
        y_test,
        predictions,
        target_names=["Legitimate", "Fraud"],
        zero_division=0
    )

    print(report)

    with open("reports/classification_report.txt", "w") as file:
        file.write(report)

    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate", "Fraud"],
        yticklabels=["Legitimate", "Fraud"]
    )

    plt.title("Random Forest - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig("reports/figures/confusion_matrix.png")
    plt.close()

    # 3. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/roc_curve.png")
    plt.close()

    # 4. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(
        y_test, probabilities
    )

    pr_auc = average_precision_score(y_test, probabilities)

    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, label=f"PR-AUC = {pr_auc:.4f}")

    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/precision_recall_curve.png")
    plt.close()

    # 5. Feature Importance
    if hasattr(model, "feature_importances_"):

        importance = pd.DataFrame({
            "Feature": X_test.columns,
            "Importance": model.feature_importances_
        })

        importance = importance.sort_values(
            by="Importance",
            ascending=False
        ).head(15)

        plt.figure(figsize=(9, 6))
        sns.barplot(
            data=importance,
            x="Importance",
            y="Feature"
        )

        plt.title("Top 15 Important Features")
        plt.tight_layout()
        plt.savefig("reports/figures/feature_importance.png")
        plt.close()

    print("\nEvaluation completed successfully!")

    print("\nVisualizations saved in:")
    print("reports/figures/")

    print("\nClassification report saved in:")
    print("reports/classification_report.txt")


if __name__ == "__main__":
    evaluate_best_model()
