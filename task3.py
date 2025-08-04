import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

df_red = pd.read_csv('winequality-red.csv', sep=';')
df_white = pd.read_csv('winequality-white.csv', sep=';')
df_red['type'] = 'red'
df_white['type'] = 'white'
df = pd.concat([df_red, df_white], ignore_index=True)

# Features (X) - we use all except 'quality'
X = df.drop('quality', axis=1)

# One-Hot Encode 'type' column
X = pd.get_dummies(X, columns=['type'], drop_first=True)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns) # Convert back to DataFrame for analysis
print("Features scaled successfully for clustering.")
print(f"X_scaled shape: {X_scaled.shape}")

print("\n--- Task 3: Discovering Natural Groupings (Clustering) ---")

# --- Step 1: Determine the Optimal Number of Clusters (K) ---
inertia_values = []
k_range = range(1, 16) # Test K from 1 to 15

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia_values.append(kmeans.inertia_)

'''plt.figure(figsize=(10, 6))
plt.plot(k_range, inertia_values, marker='o')
plt.title('Elbow Method for Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.xticks(k_range)
plt.grid(True)
plt.show()

print("Review the plot above to find the 'elbow' point. This suggests an optimal K.")

#### **Method 2: Silhouette Score**
# This method evaluates how well samples are clustered. Higher scores are better.
print("\nCalculating Silhouette Scores for different K values...")
silhouette_scores = []

# Silhouette score requires at least 2 clusters (K > 1)
for k in range(2, 16):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, cluster_labels)
    silhouette_scores.append(score)
    print(f"K = {k}: Silhouette Score = {score:.4f}")

# Plot the Silhouette Scores
plt.figure(figsize=(10, 6))
plt.plot(range(2, 16), silhouette_scores, marker='o')
plt.title('Silhouette Scores for Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Silhouette Score')
plt.xticks(range(2, 16))
plt.grid(True)
plt.show()

print("Review the plot above. The K with the highest score is often preferred.")'''

optimal_k = 2
print(f"\n--- Applying K-Means with Chosen Optimal K =2 ---")

kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['cluster_label'] = kmeans_final.fit_predict(X_scaled)

print("Distribution of wines across discovered clusters:")
print(df['cluster_label'].value_counts().sort_index())


# --- Step 3: Analyze the Characteristics of Each Cluster ---
temp_df_for_analysis = X.copy()
temp_df_for_analysis['cluster_label'] = df['cluster_label']
temp_df_for_analysis['quality'] = df['quality'] # Add original quality back for analysis

cluster_analysis = temp_df_for_analysis.groupby('cluster_label').mean()
print("\nMean values of features per cluster (using original feature scales for interpretability):")
print(cluster_analysis)

plt.figure(figsize=(12, 8))
sns.heatmap(cluster_analysis.T, cmap='viridis', annot=True, fmt=".2f", linewidths=.5)
plt.title('Mean Feature Values per Cluster')
plt.xlabel('Cluster Label')
plt.ylabel('Feature')
plt.show()

