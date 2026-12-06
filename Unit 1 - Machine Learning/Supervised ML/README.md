# Supervised Machine Learning

This folder contains two supervised learning projects built on the same e-commerce customer data: one **classification** project and one **regression** project. In each project, I apply all the supervised algorithms covered in the bootcamp so far, tune them, compare them, and choose the best model.

## Folder Contents

| File | Description |
|---|---|
| `classification.ipynb` | Predicts whether a customer will be a **high spender** next month (250 SAR or more) |
| `regression.ipynb` | Predicts **how much** a customer will spend next month (in SAR) |
| `customer_profiles_challenge.csv` | Customer profile data (420 customers) |
| `customer_transactions_challenge.csv` | Order history data (4,887 orders) |

## Problem Statement

It is September 30, and an online store wants to plan for October using only the data it has up to that date.

- **Classification:** Which customers will be high spenders in October (250 SAR or more)? This helps the marketing team focus offers on the right customers.
- **Regression:** How much will each customer spend in October? This helps the store plan stock, budgets, and marketing.

## Dataset Description

The two files are linked by `customer_id`. The orders run from June to October 2026.

| File | Rows | One row is | Main columns |
|---|---|---|---|
| `customer_profiles_challenge.csv` | 420 | A customer | City, loyalty tier, age, household size, annual income, preferred channel, support tickets, app sessions, signup date, marketing opt-in |
| `customer_transactions_challenge.csv` | 4,887 | An order | Order date, sales channel, product category, quantity, subtotal, discount, shipping fee, refund, order status, payment method, promo code |

The data is intentionally messy. It contains missing values, inconsistent text (for example `Riyadh`, `RIYADH`, and `riyadh`), dates in three different formats, impossible values (such as an age of 145 or a negative age), and duplicate orders.

## Workflow

Both notebooks follow the same steps:

1. **Exploring the data:** checking shapes, missing values, and inconsistent values.
2. **Data cleaning:** standardizing city and tier names, setting impossible ages and household sizes to missing, parsing all three date formats, and removing duplicate and invalid orders (4,834 of 4,887 orders kept).
3. **Building the target:** net order spend = items - discount + shipping - refund (cancelled orders count as 0). Each customer's October orders are added up to create the target.
4. **Feature engineering:** each customer's June to September orders are summarized into one row per customer, using features such as recency, frequency, total spend, average order value, spend in the last 30 days, discount rate, return and cancel rates, promo and app order shares, category diversity, and customer tenure.
5. **EDA:** examining the target distribution, the correlation of each feature with the target, and the differences between loyalty tiers.
6. **Preprocessing pipeline:** median imputation, a log transform on skewed money columns, `StandardScaler` for numeric columns, and one-hot encoding for categorical columns, all inside a scikit-learn `Pipeline` to prevent data leakage.
7. **Training and tuning:** an 80/20 stratified train/test split, then `GridSearchCV` with 5-fold cross-validation on the training set to tune each model's main hyperparameters.
8. **Evaluation and comparison:** each tuned model is tested once on the test set, and the best model is chosen by its cross-validation score.

## Project 1: Classification

**Target:** `high_spender_next_month` (1 = spent 250 SAR or more in October, 0 = did not). The classes are almost balanced (203 high spenders and 217 not).

**Models:** Logistic Regression, K-Nearest Neighbors, Decision Tree, Random Forest, Gradient Boosting, Support Vector Classifier (SVC), and Naive Bayes.

**Metrics:** Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and ROC-AUC.

### Results

| Model | CV F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.678** | **0.738** | **0.732** | 0.732 | **0.732** | **0.780** |
| Random Forest | 0.674 | 0.679 | 0.684 | 0.634 | 0.658 | 0.775 |
| Naive Bayes | 0.664 | 0.643 | 0.628 | 0.659 | 0.643 | 0.757 |
| KNN | 0.664 | 0.643 | 0.649 | 0.585 | 0.615 | 0.682 |
| Decision Tree | 0.661 | 0.714 | 0.707 | 0.707 | 0.707 | 0.751 |
| SVC | 0.660 | 0.726 | 0.705 | **0.756** | 0.729 | 0.764 |
| Gradient Boosting | 0.657 | 0.702 | 0.711 | 0.659 | 0.684 | 0.761 |

### Best Model: Logistic Regression (C = 0.01)

- It has the highest cross-validation F1 and the best test scores, and it correctly identified 30 of the 41 high spenders in the test set.
- After the log transform and scaling, the relationship between past behavior and being a high spender is close to linear, which a linear model captures well.
- With only 336 training customers, the more complex models had more room to learn noise, while strong regularization (C = 0.01) helped Logistic Regression generalize better.

## Project 2: Regression

**Target:** `october_net_spend`, each customer's total net spend in October (in SAR). The target is highly skewed: the median is 238 SAR, the mean is 367 SAR, and the maximum is about 5,074 SAR.

**Models:** Linear Regression, K-Nearest Neighbors, Decision Tree, Random Forest, Gradient Boosting, and Support Vector Regressor (SVR).

**Metrics:** MAE, RMSE, and R².

### Results

| Model | CV RMSE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| **Gradient Boosting** | **379.2** | 265.5 | 415.8 | 0.253 |
| Random Forest | 380.6 | 266.7 | 405.6 | 0.289 |
| SVR | 380.6 | 269.5 | 418.2 | 0.244 |
| Decision Tree | 391.1 | **258.0** | **389.2** | **0.346** |
| KNN | 392.1 | 287.1 | 438.1 | 0.171 |
| Linear Regression | 393.9 | 296.1 | 415.0 | 0.256 |

### Best Model: Gradient Boosting Regressor (learning_rate = 0.03, max_depth = 2, n_estimators = 100)

- It has the lowest cross-validation RMSE. The Decision Tree scored slightly better on the test set, but the test set has only 84 customers, so the model was selected using 5-fold cross-validation, which is more reliable.
- Its shallow trees, built one after another, capture combined patterns (such as "spent a lot and bought recently") that a straight line cannot.
- Compared with the Linear Regression baseline, it reduces the average error by about 31 SAR per customer (MAE 265 vs 296).

## Conclusion

- **Past spending is the strongest signal** in both projects, followed by app activity. Profile details such as age and income add little.
- **A more complex model is not always better.** The simplest model won the classification task, while a tuned tree ensemble won the regression task.
- **Predicting the exact amount is harder than predicting the category.** All regression models have a low R² (0.17 to 0.35), because monthly spending changes a lot and a few very big spenders are hard to predict in advance.
- **Possible improvements:** more months of history, tuning the classification decision threshold, a log transform on the regression target, and feature selection to remove weak features.

## How to Run

1. Install the required libraries:

   ```bash
   pip install pandas numpy matplotlib scikit-learn jupyter
   ```

2. Keep the two CSV files in the same folder as the notebooks.
3. Open `classification.ipynb` or `regression.ipynb` in Jupyter and run all cells.
