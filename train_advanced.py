from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import joblib

root = Path(__file__).resolve().parent
csv_path = root / "data" / "processed" / "ocm_291_clean.csv"
models_dir = root / "models"
models_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(csv_path)

# build a clean feature DataFrame with API-friendly column names
X_raw = pd.DataFrame({
    "Temp_C": df["Temp. (℃)"],
    "CH4_O2_ratio": df["CH4/O2 (mol/mol)"],
    "Total_flow_mL_min": df["Total flow (mL/min)"],
    "PAr_atm": df["PAr (atm)"],
    "M1": df["M1"],
    "M2": df["M2"],
    "M3": df["M3"],
    "Support": df["Support"],
})

y = df["C2 yield (%)"].fillna(0)

numeric_features = ["Temp_C", "CH4_O2_ratio", "Total_flow_mL_min", "PAr_atm"]
categorical_features = ["M1", "M2", "M3", "Support"]

numeric_transformer = "passthrough"

categorical_transformer = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False,
    dtype=float
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ],
    remainder="drop",
)

rf_model = RandomForestRegressor(
    n_estimators=500,
    max_depth=None,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)

pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", rf_model),
])

X_train, X_test, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42
)

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5

print("n_samples:", len(df))
print("R2:", r2)
print("RMSE:", rmse)

model_path = models_dir / "ocm_with_catalyst.pkl"
joblib.dump(pipeline, model_path)
print("Pipeline model saved to:", model_path)
