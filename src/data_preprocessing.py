
"""
Credit Card Fraud Detection
Module: Data Preprocessing
"""

import pandas as pd
from sklearn.model_selection import train_test_split


# Dataset location
DATA_PATH = "data/creditcard.csv"

# Required dataset columns
REQUIRED_COLUMNS = (
    ["Time", "Amount"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Class"]
)


def load_dataset(file_path=DATA_PATH):

    print("\nLoading transaction dataset...")

    data = pd.read_csv(file_path)

    print("Dataset loaded successfully!")

    return data


def validate_dataset(data):

    print("\nValidating dataset...")

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if data.empty:
        raise ValueError("Dataset is empty.")

    if data[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if not data["Class"].isin([0, 1]).all():
        raise ValueError("Class must contain only 0 and 1.")

    print("Dataset validation successful!")

    print("\nDuplicate records:", data.duplicated().sum())

    return data


def prepare_data(data):

    print("\nPreparing data for machine learning...")

    # Separate input features and target
    X = data.drop("Class", axis=1)
    y = data["Class"]

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nData preparation completed!")

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print("\nTraining fraud distribution:")
    print(y_train.value_counts())

    print("\nTesting fraud distribution:")
    print(y_test.value_counts())

    return X_train, X_test, y_train, y_test


def preprocess_pipeline(file_path=DATA_PATH):

    data = load_dataset(file_path)

    data = validate_dataset(data)

    X_train, X_test, y_train, y_test = prepare_data(data)

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":

    preprocess_pipeline()
