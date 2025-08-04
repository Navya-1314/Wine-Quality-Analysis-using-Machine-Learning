import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA # For PCA
from sklearn.manifold import TSNE     # For t-SNE

df_red = pd.read_csv('winequality-red.csv', sep=';')
df_white = pd.read_csv('winequality-white.csv', sep=';')
df_red['type'] = 'red'
df_white['type'] = 'white'
df = pd.concat([df_red, df_white], ignore_index=True)

X = df.drop('quality', axis=1)
# Keep original quality for coloring plots later
original_quality = df['quality']
# Convert quality to categories for coloring plots
quality_bins = [df['quality'].min() - 0.1, 5.5, 6.5, df['quality'].max() + 0.1]
quality_labels = ['Low', 'Medium', 'High']
quality_category = pd.cut(df['quality'], bins=quality_bins, labels=quality_labels, include_lowest=True, right=False)


X = pd.get_dummies(X, columns=['type'], drop_first=True)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Features scaled successfully.")
print(f"X_scaled shape: {X_scaled.shape}")

#1. Initialize PCA to reduce to 2 components for 2D visualization
print("\nApplying PCA for Dimensionality Reduction...")
pca = PCA(n_components=2, random_state=42)

# 2. Fit PCA to your scaled data and transform it
'''X_pca = pca.fit_transform(X_scaled)

# 3. Create a DataFrame for easier plotting
pca_df = pd.DataFrame(data=X_pca, columns=['Principal Component 1', 'Principal Component 2'])
pca_df['Type_White'] = X['type_white'] # Use the one-hot encoded 'type'
pca_df['Quality_Category'] = quality_category
pca_df['Original_Quality'] = original_quality

# 4. Plot the PCA results, colored by different attributes
plt.figure(figsize=(14, 7))

# Plot 1: Colored by Wine Type (Red/White)
plt.subplot(1, 2, 1) # 1 row, 2 columns, first plot
sns.scatterplot(x='Principal Component 1', y='Principal Component 2',
                hue='Type_White', # Color points by wine type (0=red, 1=white)
                palette='coolwarm', # Choose a diverging color palette
                data=pca_df,
                legend='full',
                alpha=0.7)
plt.title('PCA: Wine Relationships by Type')
plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)')
plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)')
plt.grid(True)

# Plot 2: Colored by Quality Category (Low/Medium/High)
plt.subplot(1, 2, 2) # 1 row, 2 columns, second plot
sns.scatterplot(x='Principal Component 1', y='Principal Component 2',
                hue='Quality_Category', # Color points by quality category
                palette='viridis', # Choose a sequential color palette
                data=pca_df,
                legend='full',
                alpha=0.7)
plt.title('PCA: Wine Relationships by Quality Category')
plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)')
plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)')
plt.grid(True)

plt.tight_layout() # Adjusts plot parameters for a tight layout
plt.show()

print(f"\nPCA Explained Variance Ratios:")
print(f"  Principal Component 1: {pca.explained_variance_ratio_[0]:.4f}")
print(f"  Principal Component 2: {pca.explained_variance_ratio_[1]:.4f}")
print(f"  Total variance explained by 2 PCs: {pca.explained_variance_ratio_.sum():.4f}")'''

### **Method 2: t-Distributed Stochastic Neighbor Embedding (t-SNE)**

# 1. Initialize t-SNE to reduce to 2 components for 2D visualization
# 'perplexity': Balance between local and global aspects of data.
#              Should be between 5 and 50. Default is 30.
#              Needs tuning based on dataset size and structure.
# 'n_iter': Number of iterations. Higher often gives better results but takes longer.
# 'learning_rate': How quickly points move.
print("\nApplying t-SNE for Dimensionality Reduction (this may take a moment)...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)

# 2. Fit t-SNE to your scaled data and transform it
# t-SNE is computationally more intensive than PCA
X_tsne = tsne.fit_transform(X_scaled)

# 3. Create a DataFrame for easier plotting
tsne_df = pd.DataFrame(data=X_tsne, columns=['t-SNE Component 1', 't-SNE Component 2'])

# Add original 'type_white' and 'quality_category' for coloring the plots
tsne_df['Type_White'] = X['type_white']
tsne_df['Quality_Category'] = quality_category
tsne_df['Original_Quality'] = original_quality


# 4. Plot the t-SNE results, colored by different attributes
plt.figure(figsize=(14, 7))

# Plot 1: Colored by Wine Type (Red/White)
plt.subplot(1, 2, 1)
sns.scatterplot(x='t-SNE Component 1', y='t-SNE Component 2',
                hue='Type_White',
                palette='coolwarm',
                data=tsne_df,
                legend='full',
                alpha=0.7)
plt.title('t-SNE: Wine Relationships by Type')
plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')
plt.grid(True)

# Plot 2: Colored by Quality Category (Low/Medium/High)
plt.subplot(1, 2, 2)
sns.scatterplot(x='t-SNE Component 1', y='t-SNE Component 2',
                hue='Quality_Category',
                palette='viridis',
                data=tsne_df,
                legend='full',
                alpha=0.7)
plt.title('t-SNE: Wine Relationships by Quality Category')
plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')
plt.grid(True)

plt.tight_layout()
plt.show()