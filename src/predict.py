
import joblib
import pandas as pd

from src.feature_engineering import engineer_features


def predict_transaction(transaction):

    # Load the saved best model
    saved_data = joblib.load("models/best_model.pkl")

    model = saved_data["model"]
    threshold = saved_data.get("threshold", 0.50)

    # Convert transaction into DataFrame
    transaction_df = pd.DataFrame([transaction])

    # Apply the same feature engineering
    transaction_df = engineer_features(transaction_df)

    # Generate fraud probability
    probability = model.predict_proba(transaction_df)[0][1]

    # Apply classification threshold
    prediction = int(probability >= threshold)

    result = {
        "Prediction": prediction,
        "Fraud Probability": round(float(probability) * 100, 2),
        "Status": "Fraudulent" if prediction == 1 else "Legitimate"
    }

    return result


if __name__ == "__main__":

    # Example transaction for testing
    sample_transaction = {
        "Time": 10000,
        "Amount": 149.50,
        **{f"V{i}": 0.0 for i in range(1, 29)}
    }

    result = predict_transaction(sample_transaction)

    print("\nTRANSACTION PREDICTION")
    print("=" * 40)

    for key, value in result.items():
        print(f"{key}: {value}")
