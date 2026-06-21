from pathlib import Path
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# paths
root = Path(__file__).resolve().parent
models_dir = root / "models"
model_path = models_dir / "ocm_with_catalyst.pkl"
csv_path = root / "data" / "processed" / "ocm_291_clean.csv"

# load dataset to get columns (for one-hot alignment)
df = pd.read_csv(csv_path)

numeric_cols = [
    "Temp. (℃)",
    "CH4/O2 (mol/mol)",
    "Total flow (mL/min)",
    "PAr (atm)",
]

cat_cols = ["M1", "M2", "M3", "Support"]

# build a template for one-hot columns based on training data
df_cat_template = pd.get_dummies(df[cat_cols].fillna("None"), prefix=cat_cols)
one_hot_columns = df_cat_template.columns.tolist()

# load trained model
model = joblib.load(model_path)

app = FastAPI(title="CatLife-OCM API", version="0.1.0")


class OCMInput(BaseModel):
    temp_c: float
    ch4_o2: float
    total_flow: float
    par_atm: float
    M1: Optional[str] = None
    M2: Optional[str] = None
    M3: Optional[str] = None
    Support: Optional[str] = None


class OCMOutput(BaseModel):
    C2_yield_pred: float


def build_feature_vector(payload: OCMInput) -> pd.DataFrame:
    # numeric part
    num_data = {
        "Temp. (℃)": [payload.temp_c],
        "CH4/O2 (mol/mol)": [payload.ch4_o2],
        "Total flow (mL/min)": [payload.total_flow],
        "PAr (atm)": [payload.par_atm],
    }
    df_num = pd.DataFrame(num_data)

    # categorical part as one-row DataFrame
    cat_data = {
        "M1": [payload.M1 if payload.M1 is not None else "None"],
        "M2": [payload.M2 if payload.M2 is not None else "None"],
        "M3": [payload.M3 if payload.M3 is not None else "None"],
        "Support": [payload.Support if payload.Support is not None else "None"],
    }
    df_cat = pd.DataFrame(cat_data)

    # one-hot encode and align columns with training template
    df_cat_oh = pd.get_dummies(df_cat, prefix=cat_cols)

    # reindex to have exactly the same one-hot columns as in training
    df_cat_oh = df_cat_oh.reindex(columns=one_hot_columns, fill_value=0)

    # concat numeric + cat
    X = pd.concat([df_num, df_cat_oh], axis=1)
    return X


@app.get("/")
def root_endpoint():
    return {"message": "CatLife-OCM API is running."}


@app.post("/predict", response_model=OCMOutput)
def predict(payload: OCMInput):
    X = build_feature_vector(payload)
    y_pred = model.predict(X)[0]
    return OCMOutput(C2_yield_pred=float(y_pred))
