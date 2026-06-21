from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib

root = Path(__file__).resolve().parent
csv_path = root / "data" / "processed" / "ocm_291_clean.csv"
models_dir = root / "models"

models_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(csv_path)

numeric_cols = [
    "Temp. (℃)",
    "CH4/O2 (mol/mol)",
    "Total flow (mL/min)",
    "PAr (atm)",
]

X = df[numeric_cols].fillna(0)
y = df["C2 yield (%)"].fillna(0)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42,
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5

print("R2:", r2)
print("RMSE:", rmse)

model_path = models_dir / "ocm_baseline.pkl"
joblib.dump(model, model_path)
print("Model saved to:", model_path)
