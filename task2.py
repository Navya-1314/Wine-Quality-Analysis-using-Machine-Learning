import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import xgboost as xgb # Uncomment if using XGBoost

# --- Helper Function for Printing Regression Metrics ---
def print_regression_metrics(y_true, y_pred, model_name):
    """Calculates and prints common regression evaluation metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print(f"\n--- {model_name} Metrics ---")
    print(f"  MAE: {mae:.4f}")
    print(f"  MSE: {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R2: {r2:.4f}")

# --- 1. Load and Combine Data ---
print("--- 1. Loading and Combining Data ---")
try:
    df_red = pd.read_csv('winequality-red.csv', sep=';')
    df_white = pd.read_csv('winequality-white.csv', sep=';')
except FileNotFoundError:
    print("Error: Ensure CSV files are in the script's directory.")
    exit()

df_red['type'] = 'red'
df_white['type'] = 'white'
df = pd.concat([df_red, df_white], ignore_index=True)
print(f"Combined DataFrame shape: {df.shape}")

# --- 2. Separate Features (X) and Target (y) ---
# y is the continuous 'quality' score for regression.
print("\n--- 2. Separating Features (X) and Target (y) ---")
X = df.drop('quality', axis=1)
y = df['quality']
print(f"Features (X) shape: {X.shape}")
print(f"Target (y) shape: {y.shape}")

# --- 3. Handle Categorical Features (One-Hot Encode 'type') ---
print("\n--- 3. One-Hot Encoding 'type' feature ---")
X = pd.get_dummies(X, columns=['type'], drop_first=True) # drop_first avoids multicollinearity
print(f"Features (X) shape after One-Hot Encoding: {X.shape}")

# --- 4. Split Data into Training and Testing Sets ---
print("\n--- 4. Splitting Data into Training and Testing Sets ---")
# No 'stratify' for continuous target (regression).
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training set shapes: X_train {X_train.shape}, y_train {y_train.shape}")
print(f"Testing set shapes: X_test {X_test.shape}, y_test {y_test.shape}")

# --- 5. Feature Scaling ---
print("\n--- 5. Scaling Features ---")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train) # Fit and transform on training data
X_test_scaled = scaler.transform(X_test)       # Transform test data using fitted scaler
print("Features scaled successfully.")

# --- 6. Train and Tune Random Forest Regressor ---
print("\n--- 6. Training and Tuning Random Forest Regressor ---")
from scipy.stats import randint # For integer distributions in RandomizedSearchCV

param_dist = {
    'n_estimators': randint(100, 500),
    'max_features': ['sqrt', 'log2', None],
    'max_depth': randint(10, 50),
    'min_samples_split': randint(2, 20),
    'min_samples_leaf': randint(1, 10),
    'bootstrap': [True, False]
}

rf = RandomForestRegressor(random_state=42)

# RandomizedSearchCV setup
random_search = RandomizedSearchCV(estimator=rf, param_distributions=param_dist,
                                   n_iter=50, cv=5, scoring='neg_mean_squared_error',
                                   verbose=0, random_state=42, n_jobs=-1) # verbose=0 for less output

print("Running RandomizedSearchCV...")
random_search.fit(X_train_scaled, y_train)

print(f"\nBest parameters for Random Forest: {random_search.best_params_}")
print(f"Best cross-validation negative MSE: {random_search.best_score_:.4f}")

best_rf_model = random_search.best_estimator_
y_pred_best_rf = best_rf_model.predict(X_test_scaled)
print_regression_metrics(y_test, y_pred_best_rf, "Best Tuned Random Forest Regressor")

# Visualize True vs. Predicted for best RF
print("\n--- Training XGBoost Regressor ---")
import xgboost as xgb # This import line should also be active now

# Instantiate XGBoost Regressor
xgb_reg_model = xgb.XGBRegressor(objective='reg:squarederror',
                                 n_estimators=300,
                                 learning_rate=0.05,
                                 max_depth=5,
                                 subsample=0.7,
                                 colsample_bytree=0.7,
                                 random_state=42,
                                 n_jobs=-1)

# Train the model
print("Training XGBoost Regressor...")
xgb_reg_model.fit(X_train_scaled, y_train)
print("XGBoost Regressor Model Trained.")

# Make predictions and evaluate
y_pred_xgb_reg = xgb_reg_model.predict(X_test_scaled)
print_regression_metrics(y_test, y_pred_xgb_reg, "XGBoost Regressor")

# Visualize True vs. Predicted for XGBoost
plt.figure(figsize=(10, 7))
sns.scatterplot(x=y_test, y=y_pred_xgb_reg, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('True Quality Score')
plt.ylabel('Predicted Quality Score')
plt.title('XGBoost Regressor: True vs. Predicted Quality Scores')
plt.grid(True)
plt.show()

# Visualize residuals for XGBoost
plt.figure(figsize=(10, 7))
sns.histplot(y_test - y_pred_xgb_reg, kde=True, bins=30)
plt.title('XGBoost Regressor: Distribution of Residuals')
plt.xlabel('Residual (True - Predicted)')
plt.ylabel('Frequency')
plt.grid(True)
plt.show()


print("\n--- Regression Analysis Complete ---")
