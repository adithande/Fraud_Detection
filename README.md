# Credit Card Fraud Detection using Machine Learning

## Project Overview

Fraud detection is one of the most important applications of machine learning in the financial industry.

Financial institutions process millions of transactions daily and must identify fraudulent activities in real time while minimizing false alarms.

In this project, machine learning models were used to detect fraudulent credit card transactions using an extremely imbalanced dataset.

The project compares:

- Logistic Regression
- Random Forest
- XGBoost

and evaluates their effectiveness using fraud-specific metrics such as Precision, Recall, F1-Score, and ROC-AUC.

---

## Business Problem

Credit card fraud causes billions of dollars in losses every year.

The challenge is:

> Can we identify fraudulent transactions while minimizing disruption to legitimate customers?

A good fraud detection system should:

- Detect as many frauds as possible
- Minimize false positives
- Reduce financial losses
- Improve customer trust
- Support real-time risk monitoring

---

## Dataset

### Credit Card Fraud Detection Dataset

Dataset Source:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud?

The dataset contains anonymized credit card transactions made by European cardholders.

### Dataset Summary

| Metric | Value |
|----------|----------:|
| Total Transactions | 284,807 |
| Genuine Transactions | 284,315 |
| Fraud Transactions | 492 |
| Fraud Percentage | 0.17% |

This extreme class imbalance makes fraud detection a challenging machine learning problem.



# Project Workflow

Data Loading

↓

Exploratory Data Analysis

↓

Class Imbalance Analysis

↓

Feature Engineering

↓

Train/Test Split

↓

Logistic Regression

↓

Random Forest

↓

XGBoost

↓

Model Comparison

↓

Business Recommendations

---

# Exploratory Data Analysis

## Class Distribution

| Class | Count |
|----------|----------:|
| Genuine (0) | 284,315 |
| Fraud (1) | 492 |

### Percentage Distribution

| Class | Percentage |
|----------|----------:|
| Genuine | 99.83% |
| Fraud | 0.17% |

### Key Insight

A model predicting every transaction as genuine would achieve:

```text
99.83% Accuracy
```

but would fail to detect any fraud.

Therefore accuracy alone is not a suitable metric.

---

## Transaction Amount Analysis

| Metric | Genuine | Fraud |
|----------|----------:|----------:|
| Mean Amount | 88.29 | 122.21 |
| Median Amount | 22.00 | 9.25 |

### Insight

Fraudulent transactions exhibit different spending patterns compared to legitimate transactions.

---

# Model Building

## Features

All transaction attributes except:

```python
Class
```

## Target Variable

```python
Class
```

Where:

- 0 = Genuine Transaction
- 1 = Fraudulent Transaction

---

# Model 1: Logistic Regression

## Results

### Confusion Matrix

```text
[[56851    13]
 [   29    69]]
```

### Performance

| Metric | Score |
|----------|----------:|
| Precision | 0.84 |
| Recall | 0.70 |
| F1 Score | 0.77 |
| ROC-AUC | 0.948 |

### Interpretation

- Detected 69 fraud transactions
- Missed 29 fraud transactions
- Very low false positive rate

---

# Model 2: Random Forest

## Results

### Confusion Matrix

```text
[[56859     5]
 [   17    81]]
```

### Performance

| Metric | Score |
|----------|----------:|
| Precision | 0.94 |
| Recall | 0.83 |
| F1 Score | 0.88 |
| ROC-AUC | 0.962 |

### Interpretation

- Detected 81 fraud transactions
- Missed only 17 fraud transactions
- Strong improvement over Logistic Regression

---

# Model 3: XGBoost

## Results

### Confusion Matrix

```text
[[56859     5]
 [   19    79]]
```

### Performance

| Metric | Score |
|----------|----------:|
| Precision | 0.94 |
| Recall | 0.81 |
| F1 Score | 0.87 |
| ROC-AUC | 0.977 |

### Interpretation

- Highest ROC-AUC score
- Excellent ranking capability
- Slightly lower recall than Random Forest

---

# Model Comparison

| Metric | Logistic Regression | Random Forest | XGBoost |
|----------|----------:|----------:|----------:|
| Precision | 0.84 | 0.94 | 0.94 |
| Recall | 0.70 | **0.83** | 0.81 |
| F1 Score | 0.77 | **0.88** | 0.87 |
| ROC-AUC | 0.948 | 0.962 | **0.977** |

---

# Best Model

## Random Forest

Chosen as the best model because:

- Highest Recall (83%)
- Highest F1 Score (88%)
- Excellent Precision (94%)
- Strong ROC-AUC (96.2%)

Fraud detection prioritizes catching as many fraudulent transactions as possible, making Recall a critical metric.

---

# Feature Importance (XGBoost)

| Feature | Importance |
|----------|----------:|
| V10 | 0.518 |
| V14 | 0.145 |
| V17 | 0.031 |
| V12 | 0.029 |
| V4 | 0.025 |

### Insight

The model heavily relies on a small number of transaction behavior variables to distinguish fraud from genuine activity.

---

# Business Impact

Assume:

```text
1,000,000 transactions/day
```

Fraud rate:

```text
0.17%
```

Expected frauds:

```text
≈ 1700 frauds/day
```

Using the Random Forest model:

```text
Recall = 83%
```

Estimated frauds detected:

```text
≈ 1411 frauds/day
```

Estimated frauds missed:

```text
≈ 289 frauds/day
```

This can potentially save millions in financial losses.

---

# Key Findings

## Fraud Detection Requires Specialized Metrics

Accuracy alone is misleading due to severe class imbalance.

Important metrics include:

- Precision
- Recall
- F1 Score
- ROC-AUC

---

## Tree-Based Models Outperform Linear Models

Random Forest and XGBoost significantly outperformed Logistic Regression.

---

## High Recall is Critical

Missing fraudulent transactions directly impacts financial losses.

---

## XGBoost Provides Superior Ranking Ability

XGBoost achieved the highest ROC-AUC score and can be further optimized through threshold tuning.

---

# Future Improvements

Potential enhancements:

- Threshold Optimization
- SMOTE Oversampling
- Hyperparameter Tuning
- LightGBM
- CatBoost
- Anomaly Detection Models
- Real-Time Fraud Monitoring Pipelines

---


---

# Skills Demonstrated

- Classification Modeling
- Fraud Analytics
- Imbalanced Dataset Handling
- Logistic Regression
- Random Forest
- XGBoost
- ROC-AUC Analysis
- Feature Importance Interpretation
- Business Recommendation Generation

---

## Author

**Aditya Hande**

Machine Learning & Data Science Portfolio Project