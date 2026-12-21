# Credit Card Fraud Detection Using Machine Learning

A machine learning project that identifies potentially fraudulent credit card transactions using Logistic Regression, Random Forest, and XGBoost.

The project includes data preprocessing, feature engineering, model training, performance evaluation, individual transaction prediction, and an interactive Streamlit dashboard.

## Project Overview

Credit card fraud is a major challenge in financial services. This project uses machine learning classification algorithms to distinguish between legitimate and fraudulent transactions.

The models are trained using a publicly available, anonymized credit card transaction dataset.

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost
- **Imbalanced Data Handling:** Class weights and scale_pos_weight
- **Dashboard:** Streamlit
- **Model Storage:** Joblib
- **Version Control:** Git and GitHub

## Dataset

This project uses the Credit Card Fraud Detection dataset from Kaggle, originally released by researchers at the Université Libre de Bruxelles (ULB).

Dataset characteristics:

- Total transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Fraud cases are highly underrepresented.

**Dataset download:**  
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

After downloading, place `creditcard.csv` inside the project's `data/` folder.

The dataset is excluded from this GitHub repository because of its size.

## Machine Learning Models

Three classification algorithms were implemented and compared:

1. Logistic Regression
2. Random Forest
3. XGBoost

The models use techniques to account for the highly imbalanced dataset.

### Model Performance

Results from the current 80/20 stratified train-test experiment:

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| Precision | 6.03% | 94.81% | 58.22% |
| Recall | 91.84% | 74.49% | 86.73% |
| F1 Score | 11.31% | 83.43% | 69.67% |
| PR-AUC | 71.13% | 86.15% | 85.35% |
| ROC-AUC | 97.11% | 95.67% | 98.18% |

**Selected Model: Random Forest**

Random Forest was selected based on its highest PR-AUC and F1 score in the current model comparison.

Precision, recall, and PR-AUC are especially important because fraudulent transactions represent a very small portion of the dataset.


## Project Structure

```text
financial-fraud-detection/
│
├── data/
│   └── creditcard.csv
│
├── dashboard/
│   └── app.py
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   ├── best_model.pkl
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   └── xgboost.pkl
│
├── notebooks/
│   └── exploratory_analysis.ipynb
│
├── reports/
│   ├── classification_report.txt
│   ├── model_comparison.csv
│   └── figures/
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/financial-fraud-detection.git

cd financial-fraud-detection
```

Replace `YOUR-USERNAME` with your GitHub username.

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download `creditcard.csv` from the Kaggle dataset link above and place it inside:

```text
data/creditcard.csv
```

## Running the Project

### Train machine learning models

```bash
python -m src.train
```

### Evaluate the selected model

```bash
python -m src.evaluate
```

### Test an individual transaction prediction

```bash
python -m src.predict
```

### Run the complete workflow

```bash
python main.py --task all
```

This retrains the models and generates evaluation reports.

### Launch the Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

Open the following address in your browser:

```text
http://localhost:8501
```

## Dashboard Features

The interactive dashboard provides:

- Total transaction statistics.
- Fraud versus legitimate transaction distribution.
- Selected model performance metrics.
- Confusion matrix visualization.
- Individual transaction fraud prediction.
- Fraud probability display.

## Visualizations

The project generates the following evaluation charts:

- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Feature Importance

These are saved inside `reports/figures/`.

## Key Learning Outcomes

Through this project, I implemented and explored:

- Real-world dataset preprocessing.
- Handling highly imbalanced classification problems.
- Feature engineering.
- Training and comparing multiple machine learning algorithms.
- Evaluating models using precision, recall, F1 score, PR-AUC, and ROC-AUC.
- Saving and loading trained machine learning models.
- Building an interactive dashboard using Streamlit.
- Managing a machine learning project using Git and GitHub.

## Limitations and Future Improvements

- Use a separate validation set for model selection.
- Perform hyperparameter tuning.
- Optimize the prediction threshold based on business requirements.
- Investigate duplicate transaction records.
- Add automated unit and integration tests.
- Integrate a database for transaction storage.
- Improve dashboard functionality and usability.

## Disclaimer

This is an educational and portfolio project using a publicly available anonymized dataset. It is not a production-ready financial fraud detection system and should not be used to make real financial decisions.

---

**Project:** Credit Card Fraud Detection Using Machine Learning  
**Purpose:** Machine Learning Portfolio Project