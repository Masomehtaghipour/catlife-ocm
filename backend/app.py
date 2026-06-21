from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib
from pathlib import Path
from scipy.optimize import minimize
import uuid
from datetime import datetime

# === FastAPI app ===
app = FastAPI(
    title="CatLife OCM Prediction Service",
    version="1.0",
)

# === CORS ===
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production for production use
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Pydantic schemas ===
class CatalystPredictionInput(BaseModel):
    Temp_C: float
    CH4_O2: float
    Total_flow: float
    PAr: float
    M1: str
    M2: str
    M3: str
    Support: str


class OptimizationInput(BaseModel):
    CH4_O2: float
    M1: str
    M2: str
    M3: str
    Support: str


# === Model loading ===
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "models" / "ocm_with_catalyst.pkl"

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None
    print(f"Error loading model: {e}")


# === Health check ===
@app.get("/")
def read_root():
    return {"message": "CatLife OCM backend is running"}


# === Phase 4/5: /predict endpoint ===
@app.post("/predict")
def predict_c2_yield(input_data: CatalystPredictionInput):
    """
    Receive catalyst and process conditions and return predicted C2 yield percent.
    Passive prediction mode.
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded on the server")

    input_dict = {
        "Temp_C": input_data.Temp_C,
        "CH4_O2_ratio": input_data.CH4_O2,
        "Total_flow_mL_min": input_data.Total_flow,
        "PAr_atm": input_data.PAr,
        "M1": input_data.M1,
        "M2": input_data.M2,
        "M3": input_data.M3,
        "Support": input_data.Support,
    }

    data = pd.DataFrame([input_dict])

    try:
        prediction = model.predict(data)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    return {
        "predicted_c2_yield_percent": float(prediction)
    }


# === Helper for Phase 6: evaluate model for given conditions ===
def evaluate_qrf_for_conditions(temp_c, ch4_o2, total_flow, par, m1, m2, m3, support):
    """
    Evaluate surrogate model for given operating conditions and catalyst.
    Returns mean prediction and a simple symmetric interval (p05, p95).
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded on the server")

    input_dict = {
        "Temp_C": temp_c,
        "CH4_O2_ratio": ch4_o2,
        "Total_flow_mL_min": total_flow,
        "PAr_atm": par,
        "M1": m1,
        "M2": m2,
        "M3": m3,
        "Support": support,
    }
    data = pd.DataFrame([input_dict])

    try:
        mean = float(model.predict(data)[0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed in optimizer: {e}")

    # Placeholder: symmetric +/- 5 around mean (no real quantiles yet)
    p05 = mean - 5.0
    p95 = mean + 5.0
    uncertainty = p95 - p05
    return mean, p05, p95, uncertainty


def make_objective(
    ch4_o2: float,
    m1: str,
    m2: str,
    m3: str,
    support: str,
    safety_factor: float = 0.5,
    max_uncertainty: float = 15.0,
):
    """
    Risk-aware objective: maximize mean C2 yield while penalizing predictive uncertainty.
    """

    def objective(x):
        temp_c, total_flow, par = x

        mean, p05, p95, uncertainty = evaluate_qrf_for_conditions(
            temp_c,
            ch4_o2,
            total_flow,
            par,
            m1,
            m2,
            m3,
            support,
        )

        # Hard penalty if uncertainty is above allowed band
        if uncertainty > max_uncertainty:
            return 1e6 + (uncertainty - max_uncertainty)

        # Risk-aware score (mean − λ · uncertainty)
        score = mean - (safety_factor * uncertainty)
        # We minimize, so return negative score
        return -score

    return objective


# === Phase 6: /optimize endpoint ===
@app.post("/optimize")
def optimize_conditions(input_data: OptimizationInput):
    """
    Active, uncertainty-aware decision support:
    given a fixed catalyst and CH4/O2 ratio, recommend an operating window.
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded on the server")

    SAFETY_FACTOR = 0.5
    MAX_UNCERTAINTY = 15.0

    try:
        objective = make_objective(
            ch4_o2=input_data.CH4_O2,
            m1=input_data.M1,
            m2=input_data.M2,
            m3=input_data.M3,
            support=input_data.Support,
            safety_factor=SAFETY_FACTOR,
            max_uncertainty=MAX_UNCERTAINTY,
        )

        # Initial guess and bounds: [Temp_C, Total_flow, PAr]
        x0 = [750.0, 100.0, 1.0]
        bounds = [
            (600.0, 1000.0),  # Temp_C
            (10.0, 500.0),    # Total_flow_mL_min
            (0.5, 2.0),       # PAr_atm
        ]

        result = minimize(objective, x0=x0, bounds=bounds, method="L-BFGS-B")

        temp_c_opt, total_flow_opt, par_opt = result.x

        mean, p05, p95, uncertainty = evaluate_qrf_for_conditions(
            temp_c_opt,
            input_data.CH4_O2,
            total_flow_opt,
            par_opt,
            input_data.M1,
            input_data.M2,
            input_data.M3,
            input_data.Support,
        )

        status = "SAFE" if uncertainty <= MAX_UNCERTAINTY else "CAUTION"

        return {
            "system_logic": {
                "mode": "Phase 6 – risk-aware optimization",
                "description": (
                    "The surrogate model is embedded in an optimizer that searches "
                    "for high-yield operating windows while penalizing uncertainty "
                    "and flagging risky recommendations."
                ),
            },
            "x_opt": {
                "Temp_C": float(temp_c_opt),
                "Total_flow": float(total_flow_opt),
                "PAr": float(par_opt),
            },
            "predictions": {
                "c2_yield_pct": {
                    "mean": float(mean),
                    "p05": float(p05),
                    "p95": float(p95),
                }
            },
            "uncertainty_width": float(uncertainty),
            "status": status,
            "success": bool(result.success),
            "message": result.message,
            "optimization_settings": {
                "safety_factor": SAFETY_FACTOR,
                "max_uncertainty": MAX_UNCERTAINTY,
                "objective_type": "risk-aware_yield_maximization",
            },
            "metadata": {
                "request_id": str(uuid.uuid4()),
                "timestamp": datetime.utcnow().isoformat() + "Z",
            },
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Optimization failed: {e}")
