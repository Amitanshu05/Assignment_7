# AI-ML Assignment 7 — Customer Segmentation using K-Means Clustering and PCA

## Submission Details

| Field | Value |
|---|---|
| **Name** | AMITANSHU VARSHNEY |
| **Registration Number** | 23BCE10444 |
| **Application Number** | IN26010689 |
| **Batch Number** | 2B |
| **Assignment Number** | Assignment - 7 |
| **Email Address** | amitanshu.23bce10444@vitbhopal.ac.in |
| **Public GitHub Repository Link** | https://github.com/Amitanshu05/Assignment_7 |

---

## 1. Objective

A shopping mall wants to divide its customers into different groups based on
their **annual income** and **spending behavior**, so the management can run
targeted marketing campaigns for each group.

This project builds a **K-Means Clustering** model to segment mall customers
into meaningful groups, and applies **Principal Component Analysis (PCA)** to
visualize those clusters in two dimensions.

---

## 2. Dataset

**Mall Customer Segmentation Dataset**
Kaggle link: https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python

Columns:
- `CustomerID` — unique identifier for each customer
- `Gender` — customer's gender (categorical)
- `Age` — customer's age
- `Annual Income (k$)` — annual income in thousand dollars
- `Spending Score (1-100)` — a score assigned by the mall based on customer
  spending behavior

> **Note on the data file included in this repo:** In line with the
> assignment's instruction *"Do not upload the dataset to GitHub unless its
> license explicitly allows redistribution,"* the file at `data/Mall_Customers.csv`
> in this repository is a **synthetically generated dataset** (200 rows) that
> matches the exact column structure, realistic value ranges, and cluster
> pattern of the original Kaggle dataset, produced by `generate_dataset.py`.
> This lets the notebook be run end-to-end by anyone without needing a
> Kaggle account. To reproduce the results on the **original** dataset,
> simply download `Mall_Customers.csv` from the Kaggle link above and place
> it in the `data/` folder (same file name, same columns) — no code changes
> are required.

---

## 3. Libraries Used

| Library | Purpose |
|---|---|
| `pandas` | Data loading, cleaning, and manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Plotting (elbow curve, scatter plots) |
| `seaborn` | Styled statistical visualizations |
| `scikit-learn` (`sklearn`) | `StandardScaler`, `LabelEncoder`, `KMeans`, `PCA`, `silhouette_score` |

Install everything with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## 4. Project Structure

```
MPONLINE-Assignment-7/
├── Assignment-7.ipynb        # Main Jupyter notebook (all 5 tasks, with outputs)
├── Assignment-7.py           # Same analysis as a standalone Python script
├── generate_dataset.py       # Script that generates the synthetic dataset
├── data/
│   └── Mall_Customers.csv    # Synthetic dataset (see note above)
├── images/
│   ├── elbow_curve.png       # Elbow Method plot
│   ├── cluster_scatter.png   # Clusters in original feature space
│   └── pca_clusters.png      # Clusters visualized via PCA (2D)
└── README.md
```

---

## 5. Methodology

### Task 1 — Data Understanding
- Loaded the dataset with `pandas.read_csv`.
- Displayed the first 5 records with `.head()`.
- Identified numerical features (`Age`, `Annual Income`, `Spending Score`)
  and the categorical feature (`Gender`).
- Inspected structure and statistics with `.info()` and `.describe()`.

### Task 2 — Data Preprocessing
- Checked for missing values with `.isnull().sum()` — none were found.
- Dropped the `CustomerID` column (a unique identifier, not a useful
  clustering feature).
- Encoded the categorical `Gender` column using `LabelEncoder`
  (`Female → 0`, `Male → 1`).
- Standardized the numerical features (`Annual Income`, `Spending Score`)
  using `StandardScaler`, so that both features contribute equally to the
  distance-based K-Means algorithm.

### Task 3 — Model Development
- **Elbow Method:** Trained K-Means for K = 1 to 10 and plotted the
  Within-Cluster Sum of Squares (WCSS/inertia) for each K to visually find
  the "elbow" point.
- **Model training:** Selected **K = 5** (the elbow point) and trained the
  final `KMeans` model with `init="k-means++"` for stable initialization.
- **Cluster assignment:** Added a `Cluster` column with each customer's
  assigned segment (0–4).
- **PCA:** Reduced the (scaled) `Gender`, `Age`, `Annual Income`, and
  `Spending Score` features down to 2 principal components for
  visualization.

### Task 4 — Visualization & Evaluation
- Plotted the **Elbow Curve** (WCSS vs. K).
- Plotted a **scatter plot** of clusters in the original
  Income-vs-Spending feature space, with cluster centroids marked.
- Plotted the **PCA 2D visualization** of the clusters.
- Computed the **silhouette score** to quantitatively validate cluster
  quality.
- Built a **cluster profile table** (average Age, Income, Spending Score
  per cluster) to interpret each segment.

### Task 5 — Conclusion
- Summarized key findings, business use cases, one K-Means limitation, and
  one PCA advantage (see notebook and Section 7 below).

---

## 6. Results

- **Optimal number of clusters (K):** 5, chosen via the Elbow Method.
- **Silhouette Score:** ≈ 0.66, indicating well-separated, cohesive
  clusters.
- **PCA:** The two principal components together explain ≈ 53% of the
  total variance across all four customer attributes, letting us visualize
  the customer base on a single 2D plot.

### Identified Customer Segments

| Cluster | Income | Spending | Description |
|---|---|---|---|
| 0 | Low | Low | Budget-conscious, cautious shoppers |
| 1 | Low | High | Impulsive spenders despite limited income |
| 2 | Medium | Medium | "Average" balanced customers |
| 3 | High | Low | High earners, cautious spenders (untapped potential) |
| 4 | High | High | Most valuable, premium/VIP customers |

### Visualizations

**Elbow Curve** — used to select K = 5:

![Elbow Curve](images/elbow_curve.png)

**Customer Clusters (Original Feature Space)** — Income vs. Spending Score:

![Cluster Scatter Plot](images/cluster_scatter.png)

**PCA Visualization of Clusters (2D)**:

![PCA Clusters](images/pca_clusters.png)

---

## 7. Conclusion

This project applied K-Means clustering combined with PCA to segment mall
customers using their annual income and spending score. The Elbow Method
identified five as the optimal number of clusters, and the resulting
segments — ranging from low-income/low-spending shoppers to high-income/
high-spending premium customers — give the mall's marketing team clear,
actionable groups to target. For instance, high-income/high-spending
customers can be offered VIP loyalty perks, while high-income/low-spending
customers can be targeted with personalized promotions to increase their
engagement. Businesses can use such segmentation to design differentiated
marketing campaigns, personalize offers, optimize inventory for each
segment, and improve customer retention. One **limitation of K-Means** is
that it requires the number of clusters (K) to be specified in advance and
assumes roughly spherical, similarly-sized clusters, which may not always
match real-world customer distributions. PCA's key **advantage** in this
workflow is that it made it possible to visualize and sanity-check
high-dimensional customer data in a simple 2D plot without losing most of
the meaningful variance in the data, making the clustering results much
easier to interpret and present to stakeholders.

---

## 8. How to Run

```bash
# 1. Clone the repository
git clone https://github.com/Amitanshu05/Assignment_7.git
cd MPONLINE-Assignment-7

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

# 3. (Optional) Regenerate the synthetic dataset
python generate_dataset.py

# 4. Run the notebook
jupyter notebook Assignment-7.ipynb

# — OR — run the standalone script
python Assignment-7.py
```

---

## 9. Assignment Reference

- **Topic:** Customer Segmentation using K-Means Clustering and PCA
- **Total Marks:** 10 (Task 1: 2, Task 2: 2, Task 3: 3, Task 4: 2, Task 5: 1)
- **Submission Deadline:** 29 July 2026, 11:59 PM IST
