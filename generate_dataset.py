"""
generate_dataset.py
--------------------
This script creates a LOCAL COPY of the Mall Customer Segmentation dataset
(same column structure as the Kaggle dataset:
https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

NOTE: Because the original Kaggle dataset's license does not permit
redistribution on GitHub, this script generates a statistically similar
SYNTHETIC dataset (200 rows, same columns, same realistic ranges) so that
Assignment-7.ipynb can be run end-to-end without requiring a Kaggle
account / API key.

If you want to use the ORIGINAL dataset instead:
1. Download Mall_Customers.csv from the Kaggle link above.
2. Place it inside the data/ folder, replacing the generated file.
3. Re-run the notebook - no code changes needed (column names match).
"""

import numpy as np
import pandas as pd

np.random.seed(42)

n_customers = 200

# CustomerID
customer_id = np.arange(1, n_customers + 1)

# Gender (categorical)
gender = np.random.choice(["Male", "Female"], size=n_customers, p=[0.44, 0.56])

# Age
age = np.random.randint(18, 71, size=n_customers)

# Annual Income (k$) and Spending Score (1-100)
# Generated around 5 natural centers so the dataset has realistic,
# visually separable customer segments (same spirit as the original data).
income_clusters = []
spending_clusters = []

cluster_defs = [
    # (income_mean, income_std, spending_mean, spending_std, count)
    (25, 6, 20, 8, 40),   # Low income, low spending
    (25, 6, 80, 8, 40),   # Low income, high spending
    (55, 8, 50, 10, 40),  # Medium income, medium spending
    (85, 8, 20, 8, 40),   # High income, low spending
    (85, 8, 80, 8, 40),   # High income, high spending
]

for income_mean, income_std, spend_mean, spend_std, count in cluster_defs:
    income_clusters.extend(np.random.normal(income_mean, income_std, count))
    spending_clusters.extend(np.random.normal(spend_mean, spend_std, count))

annual_income = np.clip(np.array(income_clusters), 15, 140).round(0).astype(int)
spending_score = np.clip(np.array(spending_clusters), 1, 99).round(0).astype(int)

# Shuffle so clusters aren't grouped in obvious blocks (more realistic CSV)
idx = np.random.permutation(n_customers)
annual_income = annual_income[idx]
spending_score = spending_score[idx]

df = pd.DataFrame({
    "CustomerID": customer_id,
    "Gender": gender,
    "Age": age,
    "Annual Income (k$)": annual_income,
    "Spending Score (1-100)": spending_score
})

df.to_csv("data/Mall_Customers.csv", index=False)
print("Dataset generated: data/Mall_Customers.csv")
print(df.head())
