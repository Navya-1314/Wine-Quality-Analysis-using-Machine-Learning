import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load red and white wine data
df_red = pd.read_csv("winequality-red.csv", sep=';')
df_white = pd.read_csv("winequality-white.csv", sep=';')

# Add 'type' column to differentiate
df_red['type'] = 'red'
df_white['type'] = 'white'

# Combine the datasets
df = pd.concat([df_red, df_white], ignore_index=True)

# Preview
print(df['type'].value_counts())
print(df['quality'].value_counts().sort_index())
df_cleaned = df.drop(['residual sugar', 'density', 'free sulfur dioxide'], axis=1)
print(df_cleaned.head())   # Shows the first 5 rows

#DATA VISUALIZATION

#scatterplot
import seaborn as sns
import matplotlib.pyplot as plt

# Check column names
print(df.columns)

# If not present, create the quality_category column
def quality_label(value):
    if value <= 4:
        return 'Low'
    elif value <= 6:
        return 'Medium'
    else:
        return 'High'

df['quality_category'] = df['quality'].apply(quality_label)

# Now try the plot again

plt.figure(figsize=(8,6))
sns.scatterplot(
    data=df,
    x='alcohol',
    y='volatile acidity',
    hue='quality_category',  # uses your Low/Medium/High labels
    palette='Set1',
    alpha=0.7
)
plt.xlabel('Alcohol (% vol)')
plt.ylabel('Volatile Acidity (g/dm³)')
plt.title('Alcohol vs. Volatile Acidity by Quality Category')
plt.legend(title='Quality')
plt.grid(True)
plt.show()


#correlation analysis
corr_matrix = df.corr(numeric_only=True)  # Skip non-numeric if needed

plt.figure(figsize=(12, 8))

sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title("Feature Correlation Heatmap")
plt.show()


#covariance analysis
cov_matrix = df.cov(numeric_only=True)

plt.figure(figsize=(12, 8))
sns.heatmap(cov_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title("Feature Covariance Heatmap")
plt.show()

