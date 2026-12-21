
"""
Credit Card Fraud Detection
Module: Feature Engineering
"""

import numpy as np
import pandas as pd


def engineer_features(X):
    """
    Transform transaction features for machine learning.
    """

    X = X.copy()

    # Convert elapsed seconds into hours
    X["Time_hours"] = X["Time"] / 3600

    # Reduce skewness in transaction amounts
    X["Amount_log"] = np.log1p(X["Amount"])

    # Remove original columns after transformation
    X = X.drop(columns=["Time", "Amount"])

    return X


if __name__ == "__main__":

    from src.data_preprocessing import load_dataset, validate_dataset

    data = load_dataset()
    data = validate_dataset(data)

    X = data.drop("Class", axis=1)

    engineered_data = engineer_features(X)

    print("\nFeature engineering completed!")

    print("\nOriginal feature count:", X.shape[1])
    print("New feature count:", engineered_data.shape[1])

    print("\nNew feature names:")
    print(engineered_data.columns.tolist())

    print("\nSample engineered data:")
    print(engineered_data.head())
