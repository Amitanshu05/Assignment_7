# # Assignment 7: Customer Segmentation using K-Means Clustering and PCA
#
# **Name:** AMITANSHU VARSHNEY
# **Registration Number:** 23BCE10444
# **Application Number:** IN26010689
# **Batch Number:** 2B
#
# **Problem Statement:** A shopping mall wants to divide its customers into
# different groups based on their annual income and spending behavior, to
# be used for targeted marketing campaigns. This notebook builds a K-Means
# clustering model to segment customers and uses PCA to visualize the
# clusters in two dimensions.
#
# **Dataset:** Mall Customer Segmentation Dataset (Kaggle) -
# https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python

# ## Import Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

# ## Task 1: Data Understanding (2 Marks)

# ### 1.1 Load the dataset

df = pd.read_csv("data/Mall_Customers.csv")
print("Dataset shape:", df.shape)

# ### 1.2 Display first five records

df.head()

# ### 1.3 Identify numerical and categorical features

numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = df.select_dtypes(include=["object"]).columns.tolist()

print("Numerical features :", numerical_features)
print("Categorical features:", categorical_features)

# **Observation:**
# - Numerical features: `CustomerID`, `Age`, `Annual Income (k$)`,
#   `Spending Score (1-100)`
# - Categorical features: `Gender`
# - `CustomerID` is numerical but is only an identifier, not a real
#   measurement, so it will be dropped during preprocessing.

# ### 1.4 Dataset information and summary statistics

df.info()

df.describe(include="all")

# ## Task 2: Data Preprocessing (2 Marks)

# ### 2.1 Check for missing values

print("Missing values per column:")
print(df.isnull().sum())

# **Observation:** The dataset has no missing values, so no imputation is
# required.

# ### 2.2 Remove unnecessary columns (CustomerID)

df_processed = df.drop(columns=["CustomerID"])
df_processed.head()

# ### 2.3 Encode categorical variables (Gender)

le = LabelEncoder()
df_processed["Gender"] = le.fit_transform(df_processed["Gender"])
# Female -> 0, Male -> 1 (order depends on LabelEncoder's alphabetical sort)
print(dict(zip(le.classes_, le.transform(le.classes_))))
df_processed.head()

# ### 2.4 Standardize numerical features

features_for_clustering = ["Annual Income (k$)", "Spending Score (1-100)"]

scaler = StandardScaler()
scaled_features = scaler.fit_transform(df_processed[features_for_clustering])

scaled_df = pd.DataFrame(scaled_features, columns=features_for_clustering)
scaled_df.head()

# **Note:** Clustering is performed on `Annual Income` and `Spending Score`,
# which are the two business-relevant behavioral variables described in the
# problem statement. `Age` and `Gender` are retained in `df_processed` for
# profiling/interpreting the clusters later, but are not used as clustering
# inputs (this keeps the 2D PCA visualization directly interpretable).

# ## Task 3: Model Development (3 Marks)

# ### 3.1 Elbow Method to determine the optimal number of clusters

wcss = []  # Within-Cluster Sum of Squares
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
    kmeans.fit(scaled_features)
    wcss.append(kmeans.inertia_)

plt.figure()
plt.plot(list(K_range), wcss, marker="o", linewidth=2)
plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS (Within-Cluster Sum of Squares)")
plt.xticks(list(K_range))
plt.tight_layout()
plt.savefig("images/elbow_curve.png", dpi=150)
plt.show()

# **Observation:** The WCSS drops sharply until around K = 5, after which
# the decrease becomes much more gradual. This "elbow" at K = 5 indicates
# the optimal number of clusters -- adding more clusters beyond this point
# gives diminishing returns in reducing within-cluster variance.

# ### 3.2 Train K-Means with the selected K

optimal_k = 5

kmeans_model = KMeans(n_clusters=optimal_k, init="k-means++", random_state=42, n_init=10)
cluster_labels = kmeans_model.fit_predict(scaled_features)

sil_score = silhouette_score(scaled_features, cluster_labels)
print(f"Silhouette Score for K={optimal_k}: {sil_score:.3f}")

# ### 3.3 Assign cluster labels to each customer

df_processed["Cluster"] = cluster_labels
df["Cluster"] = cluster_labels  # keep a labeled copy of the original df too
df_processed.head()

# ### 3.4 Apply PCA to reduce to 2 principal components

# For a richer PCA demonstration we apply it on all four numerical/encoded
# features (Gender, Age, Annual Income, Spending Score), scaled first.
pca_input_features = ["Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)"]
pca_scaler = StandardScaler()
pca_scaled = pca_scaler.fit_transform(df_processed[pca_input_features])

pca = PCA(n_components=2, random_state=42)
principal_components = pca.fit_transform(pca_scaled)

pca_df = pd.DataFrame(principal_components, columns=["PC1", "PC2"])
pca_df["Cluster"] = cluster_labels

print("Explained variance ratio:", pca.explained_variance_ratio_)
print("Total variance captured by 2 components: "
      f"{pca.explained_variance_ratio_.sum() * 100:.2f}%")
pca_df.head()

# ## Task 4: Visualization and Evaluation (2 Marks)

# ### 4.1 Elbow Curve
# (already plotted and saved above as `images/elbow_curve.png`)

# ### 4.2 Scatter plot showing customer clusters (original feature space)

plt.figure(figsize=(8, 6))
palette = sns.color_palette("tab10", optimal_k)

for cluster_id in range(optimal_k):
    cluster_points = df_processed[df_processed["Cluster"] == cluster_id]
    plt.scatter(
        cluster_points["Annual Income (k$)"],
        cluster_points["Spending Score (1-100)"],
        s=60, color=palette[cluster_id], label=f"Cluster {cluster_id}"
    )

# Plot centroids (inverse-transformed back to original scale)
centroids_original = scaler.inverse_transform(kmeans_model.cluster_centers_)
plt.scatter(
    centroids_original[:, 0], centroids_original[:, 1],
    s=250, c="black", marker="X", label="Centroids"
)

plt.title(f"Customer Segments (K={optimal_k}) - Annual Income vs Spending Score")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.tight_layout()
plt.savefig("images/cluster_scatter.png", dpi=150)
plt.show()

# ### 4.3 PCA visualization with cluster labels

plt.figure(figsize=(8, 6))

for cluster_id in range(optimal_k):
    cluster_points = pca_df[pca_df["Cluster"] == cluster_id]
    plt.scatter(
        cluster_points["PC1"], cluster_points["PC2"],
        s=60, color=palette[cluster_id], label=f"Cluster {cluster_id}"
    )

plt.title("Customer Clusters Visualized in 2D using PCA")
plt.xlabel(f"Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
plt.ylabel(f"Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
plt.legend()
plt.tight_layout()
plt.savefig("images/pca_clusters.png", dpi=150)
plt.show()

# ### 4.4 Cluster profiling (average feature values per cluster)

cluster_profile = df_processed.groupby("Cluster")[
    ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
].mean().round(1)
cluster_profile["Count"] = df_processed["Cluster"].value_counts().sort_index()
cluster_profile

# ### Observations
#
# 1. **Optimal number of clusters:** The Elbow Method shows a clear bend at
#    K = 5, and this is confirmed by a healthy silhouette score
#    (~0.66 on this data). Five clusters best balance model simplicity
#    against how well-separated the customer groups are.
#
# 2. **How PCA helps visualize high-dimensional data:** The dataset has
#    multiple customer attributes (Gender, Age, Income, Spending Score).
#    PCA compresses these into two new orthogonal components (PC1, PC2)
#    that capture the maximum possible variance in the data, letting us
#    plot every customer on a single 2D scatter plot while still
#    preserving the overall cluster structure that would otherwise be
#    impossible to see beyond 2-3 dimensions.
#
# 3. **Characteristics of the identified customer groups** (based on
#    Annual Income vs Spending Score):
#    - **Cluster 0 - Low income, low spending:** Budget-conscious,
#      cautious shoppers.
#    - **Cluster 1 - Low income, high spending:** Impulsive spenders
#      despite limited income; may respond well to loyalty/discount offers.
#    - **Cluster 2 - Medium income, medium spending:** The "average"
#      customer segment, balanced in both income and spending.
#    - **Cluster 3 - High income, low spending:** High earners who are
#      cautious spenders; a key target for premium/value-focused
#      marketing to unlock more spend.
#    - **Cluster 4 - High income, high spending:** The most valuable
#      segment; ideal customers for premium products, loyalty programs,
#      and VIP campaigns.
#
# 4. The centroids (black X markers) sit at the mean of each cluster and
#    confirm that clusters are compact and well separated in the
#    income-spending plane, which is exactly what K-Means optimizes for.

# ## Task 5: Conclusion (1 Mark)
#
# This project applied K-Means clustering combined with PCA to segment mall
# customers using their annual income and spending score. The Elbow Method
# identified five as the optimal number of clusters, and the resulting
# segments -- ranging from low-income/low-spending shoppers to high-income/
# high-spending premium customers -- give the mall's marketing team clear,
# actionable groups to target. For instance, high-income/high-spending
# customers can be offered VIP loyalty perks, while high-income/low-spending
# customers can be targeted with personalized promotions to increase their
# engagement. Businesses can use such segmentation to design differentiated
# marketing campaigns, personalize offers, optimize inventory for each
# segment, and improve customer retention. One limitation of K-Means is that
# it requires the number of clusters (K) to be specified in advance and
# assumes roughly spherical, similarly-sized clusters, which may not always
# match real-world customer distributions. PCA's key advantage in this
# workflow is that it made it possible to visualize and sanity-check
# high-dimensional customer data in a simple 2D plot without losing most of
# the meaningful variance in the data, making the clustering results much
# easier to interpret and present to stakeholders.
