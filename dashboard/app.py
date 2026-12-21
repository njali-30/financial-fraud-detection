
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os

sys.path.append(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

from src.feature_engineering import engineer_features


# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection System")
st.markdown(
    "Machine Learning Powered Financial Transaction Monitoring"
)

st.divider()


# ---------------------------------
# LOAD DATA AND MODEL
# ---------------------------------

@st.cache_resource
def load_model():
    return joblib.load("models/best_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("data/creditcard.csv")


saved_data = load_model()
model = saved_data["model"]
model_name = saved_data["model_name"]
threshold = saved_data.get("threshold", 0.50)

data = load_data()


# ---------------------------------
# DASHBOARD METRICS
# ---------------------------------

total_transactions = len(data)
fraud_transactions = int(data["Class"].sum())
legitimate_transactions = total_transactions - fraud_transactions
fraud_percentage = fraud_transactions / total_transactions * 100

st.subheader("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Transactions", f"{total_transactions:,}")
col2.metric("Fraud Transactions", f"{fraud_transactions:,}")
col3.metric("Legitimate Transactions", f"{legitimate_transactions:,}")
col4.metric("Fraud Percentage", f"{fraud_percentage:.3f}%")


st.divider()


# ---------------------------------
# FRAUD DISTRIBUTION
# ---------------------------------

st.subheader("Transaction Distribution")

col1, col2 = st.columns(2)

with col1:

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.pie(
        [legitimate_transactions, fraud_transactions],
        labels=["Legitimate", "Fraud"],
        autopct="%1.2f%%",
        startangle=90
    )

    ax.set_title("Fraud vs Legitimate Transactions")

    st.pyplot(fig)
    plt.close(fig)


with col2:

    distribution = pd.DataFrame({
        "Transaction Type": ["Legitimate", "Fraud"],
        "Count": [legitimate_transactions, fraud_transactions]
    })

    fig, ax = plt.subplots(figsize=(6, 4))

    sns.barplot(
        data=distribution,
        x="Transaction Type",
        y="Count",
        ax=ax
    )

    ax.set_title("Transaction Count")

    st.pyplot(fig)
    plt.close(fig)


st.divider()


# ---------------------------------
# MODEL PERFORMANCE
# ---------------------------------

st.subheader("Machine Learning Model Performance")

st.write("Selected Model:", model_name)

X = data.drop("Class", axis=1)
y = data["Class"]

# Reproduce the original test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_test = engineer_features(X_test)

probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
pr_auc = average_precision_score(y_test, probabilities)
roc_auc = roc_auc_score(y_test, probabilities)

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Precision", f"{precision:.2%}")
col2.metric("Recall", f"{recall:.2%}")
col3.metric("F1 Score", f"{f1:.2%}")
col4.metric("PR-AUC", f"{pr_auc:.2%}")
col5.metric("ROC-AUC", f"{roc_auc:.2%}")


# ---------------------------------
# CONFUSION MATRIX
# ---------------------------------

st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, predictions)

fig, ax = plt.subplots(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Legitimate", "Fraud"],
    yticklabels=["Legitimate", "Fraud"],
    ax=ax
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)
plt.close(fig)


st.divider()


# ---------------------------------
# INDIVIDUAL TRANSACTION PREDICTION
# ---------------------------------

st.subheader("Check Individual Transaction")

st.write(
    "Enter transaction information below to check whether "
    "the transaction may be fraudulent."
)

with st.form("transaction_form"):

    amount = st.number_input(
        "Transaction Amount",
        min_value=0.0,
        value=100.0,
        step=10.0
    )

    time = st.number_input(
        "Transaction Time (seconds)",
        min_value=0,
        value=10000
    )

    st.write("Enter the 28 anonymized transaction features.")

    feature_values = {}

    cols = st.columns(4)

    for i in range(1, 29):

        with cols[(i - 1) % 4]:

            feature_values[f"V{i}"] = st.number_input(
                f"V{i}",
                value=0.0,
                key=f"feature_{i}"
            )

    submitted = st.form_submit_button(
        "Predict Transaction"
    )

    if submitted:

        transaction = {
            "Time": time,
            "Amount": amount,
            **feature_values
        }

        transaction_df = pd.DataFrame([transaction])

        transaction_df = engineer_features(transaction_df)

        probability = model.predict_proba(transaction_df)[0][1]

        prediction = int(probability >= threshold)

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            "Fraud Probability",
            f"{probability * 100:.2f}%"
        )

        if prediction == 1:

            st.error("⚠️ Potential Fraudulent Transaction Detected!")

        else:

            st.success("✅ Transaction Classified as Legitimate")


st.divider()

st.caption(
    "Educational fraud detection project | "
    "Dataset: Public anonymized credit card transactions"
)
