"""
Phase 5: QRF Training Script for C2 Yield
Train RandomForestQuantileRegressor on cleaned_ocm_data.xlsx
"""

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from quantile_forest import RandomForestQuantileRegressor

# 1. Load data
file_path = 'data/processed/cleaned_ocm_data.xlsx'
df = pd.read_excel(file_path)

# 2. Setup columns
feature_cols = [
    "M1", "M2", "M3", "Support",
    "Temp. (℃)", "CH4/O2 (mol/mol)", "Total flow (mL/min)", "PAr (atm)"
]
target_col = "C2 yield (%)"

# 3. Encoding categorical features
le_dict = {}
for col in ["M1", "M2", "M3", "Support"]:
    le = LabelEncoder()
    # Ensure column is string to avoid mixed type issues
    df[col] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

# 4. Prepare data
data_clean = df[feature_cols + [target_col]].dropna()
X = data_clean[feature_cols]
y = data_clean[target_col]

# 5. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train model
# n_jobs=-1 uses all CPU cores for faster training
model = RandomForestQuantileRegressor(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 7. Predict quantiles (Single pass for efficiency)
quantiles = [0.05, 0.50, 0.95]
preds = model.predict(X_test, quantiles=quantiles)
q05_all, q50_all, q95_all = preds[:, 0], preds[:, 1], preds[:, 2]

# 8. Compute empirical coverage
coverage_rate = np.mean((q05_all <= y_test.values) & (y_test.values <= q95_all))
print(f"\nEmpirical coverage (P05-P95) on test set: {coverage_rate:.3f}")

# 9. Save model and encoders
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/qrf_yield.pkl")
joblib.dump(le_dict, "models/label_encoders.pkl")

print("Model and label encoders successfully saved to models/")
