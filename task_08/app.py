# Cell 1: Imports & settings
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.datasets import make_blobs

sns.set_theme(style="whitegrid")
%matplotlib inline

# outputs directory
os.makedirs("outputs", exist_ok=True)
# Cell 2: Load data (Option A: Mall Customers CSV; Option B: synthetic fallback)
data_path = "data/Mall_Customers.csv"
if os.path.exists(data_path):
    df = pd.read_csv(data_path)
    print("Loaded Mall_Customers.csv")
else:
    print("Mall_Customers.csv not found — using synthetic dataset (make_blobs).")
    X_blob, y_blob = make_blobs(n_samples=300, centers=5, cluster_std=1.1, random_state=42)
    df = pd.DataFrame(X_blob, columns=["Feature_1", "Feature_2"])
    
df.shape, df.head()
# Cell 3: Quick data inspection & choose features
df.info()
display(df.describe().T)

# If Mall dataset, pick common useful features:
if set(["Annual Income (k$)","Spending Score (1-100)","Age"]).issubset(df.columns):
    features = ["Age","Annual Income (k$)","Spending Score (1-100)"]
elif set(["Annual Income (k$)","Spending Score (1-100)"]).issubset(df.columns):
    features = ["Annual Income (k$)","Spending Score (1-100)"]
else:
    # fallback: numeric columns only (drop ID)
    features = df.select_dtypes(include=[np.number]).columns.tolist()
    # try to exclude 'CustomerID' or first column if it's an ID
    if "CustomerID" in features:
        features.remove("CustomerID")
print("Selected features:", features)
X = df[features].copy()
X.head()
# Cell 4: Handle missing values & scale features
print("Missing values per column:\n", X.isnull().sum())

# Simple imputation: drop rows with missing numeric values (or you can impute)
X = X.dropna().reset_index(drop=True)

# Scale features before KMeans
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Cell 5: Optional — PCA to 2D for visualization (keeps components for plotting)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
plt.figure(figsize=(7,5))
plt.scatter(X_pca[:,0], X_pca[:,1], s=40, alpha=0.7)
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.title("PCA projection (2D) of scaled data — no clusters yet")
plt.savefig("outputs/pca_2d_scatter.png", dpi=150, bbox_inches="tight")
plt.show()
# Cell 6: Elbow method (inertia) to choose K
inertia = []
K_range = range(1,11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(7,4))
plt.plot(K_range, inertia, marker='o')
plt.xticks(K_range)
plt.xlabel("Number of clusters K")
plt.ylabel("Inertia (SSE)")
plt.title("Elbow Method — Inertia vs K")
plt.grid(True)
plt.savefig("outputs/elbow_inertia.png", dpi=150, bbox_inches="tight")
plt.show()
# Cell 7: Silhouette score to complement Elbow
sil_scores = []
K_range_sil = range(2,11)  # silhouette undefined for K=1
for k in K_range_sil:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    sil_scores.append(sil)

plt.figure(figsize=(7,4))
plt.plot(list(K_range_sil), sil_scores, marker='o')
plt.xticks(list(K_range_sil))
plt.xlabel("Number of clusters K")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score vs K")
plt.grid(True)
plt.savefig("outputs/silhouette_scores.png", dpi=150, bbox_inches="tight")
plt.show()

best_k_by_sil = K_range_sil[int(np.argmax(sil_scores))]
print("Best K by silhouette:", best_k_by_sil)
# Cell 8: Fit final KMeans with chosen K (example: choose K by inspecting previous plots)
# If silhouette gave a best_k_by_sil, use it; otherwise set K=4 (pick reasonable default)
K_final = int(best_k_by_sil) if 'best_k_by_sil' in locals() else 4
print("Using K_final =", K_final)

kmeans = KMeans(n_clusters=K_final, random_state=42, n_init=20)
cluster_labels = kmeans.fit_predict(X_scaled)

# attach labels and cluster centers (in original feature space)
df_clusters = X.copy()
df_clusters["cluster"] = cluster_labels
centers_scaled = kmeans.cluster_centers_
centers_original = scaler.inverse_transform(centers_scaled)
centers_df = pd.DataFrame(centers_original, columns=X.columns)
centers_df["cluster"] = range(0, K_final)
centers_df
# Cell 9: Visualize clusters on PCA 2D projection
plt.figure(figsize=(8,6))
palette = sns.color_palette("tab10", K_final)
for cluster in range(K_final):
    mask = (cluster_labels == cluster)
    plt.scatter(X_pca[mask,0], X_pca[mask,1], s=40, alpha=0.7, label=f"Cluster {cluster}")

# transform centers to PCA space for plotting (scale -> PCA)
centers_pca = pca.transform(centers_scaled)
plt.scatter(centers_pca[:,0], centers_pca[:,1], c="black", s=130, marker="X", label="Centers")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.title(f"KMeans clusters (K={K_final}) on PCA projection")
plt.legend()
plt.savefig("outputs/clusters_pca.png", dpi=150, bbox_inches="tight")
plt.show()
# Cell 9: Visualize clusters on PCA 2D projection
plt.figure(figsize=(8,6))
palette = sns.color_palette("tab10", K_final)
for cluster in range(K_final):
    mask = (cluster_labels == cluster)
    plt.scatter(X_pca[mask,0], X_pca[mask,1], s=40, alpha=0.7, label=f"Cluster {cluster}")

# transform centers to PCA space for plotting (scale -> PCA)
centers_pca = pca.transform(centers_scaled)
plt.scatter(centers_pca[:,0], centers_pca[:,1], c="black", s=130, marker="X", label="Centers")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.title(f"KMeans clusters (K={K_final}) on PCA projection")
plt.legend()
plt.savefig("outputs/clusters_pca.png", dpi=150, bbox_inches="tight")
plt.show()
# Cell 10: Cluster profiles — summary statistics per cluster (in original scale)
profile = df_clusters.groupby("cluster").agg(["count","mean","std"]).T
# Simpler view: mean of each feature per cluster
cluster_means = df_clusters.groupby("cluster").mean()
cluster_sizes = df_clusters["cluster"].value_counts().sort_index()
print("Cluster sizes:\n", cluster_sizes)
print("\nCluster centers (original feature scale):\n", centers_df.set_index("cluster"))
print("\nCluster means:\n", cluster_means)
# Save profiles
cluster_means.to_csv("outputs/cluster_means.csv")
centers_df.to_csv("outputs/cluster_centers.csv", index=False)
# Cell 11: Silhouette plot (detailed) for chosen K
# (optional but very helpful to visualize per-sample silhouette)
import matplotlib.cm as cm

sample_silhouette_values = silhouette_samples(X_scaled, cluster_labels)
y_lower = 10
plt.figure(figsize=(8,6))
for i in range(K_final):
    ith_cluster_sil_vals = sample_silhouette_values[cluster_labels == i]
    ith_cluster_sil_vals.sort()
    size_cluster_i = ith_cluster_sil_vals.shape[0]
    y_upper = y_lower + size_cluster_i
    color = cm.nipy_spectral(float(i) / K_final)
    plt.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_cluster_sil_vals,
                      facecolor=color, edgecolor=color, alpha=0.7)
    plt.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
    y_lower = y_upper + 10  # 10 for spacing
plt.xlabel("Silhouette coefficient")
plt.ylabel("Cluster label")
plt.title(f"Silhouette plot for K = {K_final}")
plt.axvline(x=silhouette_score(X_scaled, cluster_labels), color="red", linestyle="--")
plt.savefig("outputs/silhouette_plot.png", dpi=150, bbox_inches="tight")
plt.show()
# Cell 12: Save dataset with cluster labels
# If original df had more columns, you might want to join labels back to original dataframe
df_with_clusters = df.copy()
# we added cluster labels for the features-only df; ensure alignment
df_with_clusters = df_with_clusters.loc[df_clusters.index].copy()
df_with_clusters["cluster"] = df_clusters["cluster"].values
df_with_clusters.to_csv("outputs/data_with_clusters.csv", index=False)
print("Saved data_with_clusters.csv to outputs/")

