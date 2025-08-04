import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

# Load datasets
red_df = pd.read_csv("winequality-red.csv", sep=';')
white_df = pd.read_csv("winequality-white.csv", sep=';')

# Add type column
red_df['type'] = 'red'
white_df['type'] = 'white'

# Merge datasets
wine_df = pd.concat([red_df, white_df], axis=0)

# Drop less relevant features
wine_df = wine_df.drop(['free sulfur dioxide', 'residual sugar'], axis=1)

# Bin quality scores
def quality_bin(q):
    if q <= 5:
        return 'Low'
    elif q == 6:
        return 'Medium'
    else:
        return 'High'

wine_df['quality'] = wine_df['quality'].apply(quality_bin)

# Encode 'type' column
wine_df['type'] = wine_df['type'].map({'red': 0, 'white': 1})

# Separate features and labels
X = wine_df.drop('quality', axis=1)
y = wine_df['quality']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

# ---------------------------
# 1️⃣ Random Forest Classifier
# ---------------------------

# Define pipeline
rf_pipeline = ImbPipeline(steps=[
    ('smote', SMOTE(random_state=42)),
    ('scaler', StandardScaler()),
    ('rf', RandomForestClassifier(random_state=42))
])

# Train basic Random Forest
rf_pipeline.fit(X_train, y_train)

# Predict and evaluate
rf_preds = rf_pipeline.predict(X_test)
print("Random Forest - Default Parameters")
print(classification_report(y_test, rf_preds))
print("Accuracy:", accuracy_score(y_test, rf_preds))

# Hyperparameter tuning
rf_param_grid = {
    'rf__n_estimators': [100, 200, 300, 500, 700, 987],
    'rf__max_depth': [10, 15, 20, 23],
    'rf__min_samples_split': [2, 5],
    'rf__min_samples_leaf': [1, 2],
    'rf__max_features': [0.3, 0.5, 'sqrt']
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

search_rf = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=rf_param_grid,
    n_iter=15,
    scoring='accuracy',
    cv=cv,
    n_jobs=-1,
    verbose=1,
    random_state=42
)

search_rf.fit(X_train, y_train)
print("\nBest RF Params:", search_rf.best_params_)
print("CV Accuracy:", search_rf.best_score_)

# ---------------------------
# 2️⃣ XGBoost Classifier
# ---------------------------

# Encode target labels for XGBoost
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)

# SMOTE on encoded labels
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train_enc)

# Scale data
scaler = StandardScaler()
X_resampled_scaled = scaler.fit_transform(X_resampled)
X_test_scaled = scaler.transform(X_test)

# XGBoost model
xgb_model = XGBClassifier(objective='multi:softprob', num_class=3, eval_metric='mlogloss', random_state=42)

# Hyperparameter grid
xgb_param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 6, 8],
    'learning_rate': [0.05, 0.1],
    'subsample': [0.8, 1],
    'colsample_bytree': [0.8, 1]
}

# GridSearchCV for XGBoost
search_xgb = GridSearchCV(
    estimator=xgb_model,
    param_grid=xgb_param_grid,
    scoring='f1_macro',
    cv=cv,
    n_jobs=-1,
    verbose=1
)

search_xgb.fit(X_resampled_scaled, y_resampled)

# Evaluate XGBoost
xgb_preds_enc = search_xgb.predict(X_test_scaled)
xgb_preds = le.inverse_transform(xgb_preds_enc)

print("\nBest XGB Params:", search_xgb.best_params_)
print("CV f1-score:", search_xgb.best_score_)
print("\nXGBoost Classification Report:")
print(classification_report(y_test, xgb_preds))
print("Accuracy:", accuracy_score(y_test, xgb_preds))