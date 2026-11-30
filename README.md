# Week 2 – Machine Learning Assessment

## Project Title
Bank Loan Default Prediction and Customer Segmentation

## 1. Objective
The objective is to develop machine learning models to predict bank loan defaults, estimate requested loan amounts and segment customers using clustering.

## 2. Dataset
A synthetic dataset containing 1,000 customer records was generated.

Features include:
- Age
- Annual Income
- Employment Years
- Credit Score
- Debt-to-Income Ratio
- Loan Amount
- Loan Term
- Interest Rate
- Employment Type
- Education Level
- Property Type

Target variable: `loan_default`

- 0 – No default
- 1 – Default

## 3. Task 1 – Concepts, Splits and Leakage
- Performed 60/20/20 train-validation-test splitting.
- Demonstrated decision tree overfitting using five tree depths.
- Performed five-fold Logistic Regression cross-validation.
- Demonstrated incorrect and correct scaling procedures.
- Explained supervised and unsupervised learning.
- Documented the seven-step ML workflow.

## 4. Task 2 – Preprocessing and Pipeline
- Handled missing values using SimpleImputer.
- Tested KNNImputer.
- Applied OneHotEncoder and OrdinalEncoder.
- Applied StandardScaler.
- Created three engineered features.
- Built a ColumnTransformer and Pipeline.
- Saved and loaded the trained pipeline using Joblib.
- Predicted outcomes for three new customers.

## 5. Task 3 – Supervised and Unsupervised Models
Classification models:
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Regression models:
- Linear Regression
- Ridge Regression
- Lasso Regression

Clustering:
- K-Means with k values from 2 to 8.
- Elbow method.
- Silhouette score analysis.

## 6. Task 4 – Evaluation and Tuning
- Calculated Accuracy, Precision, Recall and F1-score.
- Generated confusion matrices.
- Compared ROC curves and AUC.
- Selected a threshold targeting at least 75% recall.
- Applied GridSearchCV to Random Forest.
- Applied RandomizedSearchCV to XGBoost with 15 iterations.
- Compared regression performance against a mean baseline.
- Evaluated the selected classifier on the untouched test dataset.

## 7. Conclusion
The assessment demonstrates an end-to-end machine learning workflow, including data preparation, feature engineering, model development, model evaluation, hyperparameter tuning, customer segmentation and model saving.

The project provides a foundation for understanding how machine learning can support banking decisions.
