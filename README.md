# customer-churn-prediction-system
Machine learning based Customer Churn Prediction System using Python and Streamlit.

# Customer Churn Prediction System

## Overview
A machine learning web application that estimates the probability of a telecom customer churning, so that retention efforts can be prioritised. It uses the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) from Kaggle (7,043 rows, 21 columns). In this data, 26.54% of customers churned.

## Features
- Overview dashboard with key churn figures
- Exploratory analysis of customer segments
- Churn prediction for a single customer, with risk level and suggested retention actions
- Batch scoring for many customers at once
- Model performance page

## Technology Used
- Python
- Pandas and NumPy for data processing
- Scikit-learn for preprocessing and modelling
- Plotly for charts
- Joblib for saving the model
- Streamlit for the web application

## Project Files
```
├── data/                  Dataset
├── src/
│   ├── __init__.py        Marks src as a package
│   ├── data_utils.py      Data loading and preparation
│   ├── train.py           Model training and saving
│   └── ui_components.py   Reusable interface elements
├── app.py                 Streamlit application
├── requirements.txt       Python dependencies
├── Project_Report.pdf     Project report
├── .gitignore
└── README.md
```

## Models and Results
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Gradient Boosting (selected) | 0.799 | 0.660 | 0.503 | 0.571 | 0.8437 |
| Logistic Regression | 0.806 | 0.658 | 0.561 | 0.606 | 0.8421 |
| Balanced Logistic Regression | 0.737 | 0.503 | 0.783 | 0.613 | 0.8417 |
| Random Forest | 0.769 | 0.547 | 0.751 | 0.633 | 0.8408 |

Gradient Boosting was selected for the highest ROC-AUC, although the margin is very small. Lowering its threshold from 0.50 to 0.35 raises recall to 0.711 and F1 to 0.633, with precision at 0.570. The threshold was chosen on test data, so these figures may be slightly optimistic.

## How to Run
```
git clone https://github.com/satasiyaNyujal/customer-churn-prediction-system
cd customer-churn-prediction-system
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
streamlit run app.py
```
On Mac or Linux, use `source venv/bin/activate` to activate the environment.
