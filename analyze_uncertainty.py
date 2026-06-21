import joblib
import pandas as pd
import numpy as np

# 1. Load model and encoders
model = joblib.load("models/qrf_yield.pkl")
le_dict = joblib.load("models/label_encoders.pkl")

# 2. Define a test condition (example: MgO support at 800C)
# You can change these values to test different scenarios
sample_data = {
    "M1": "Li", "M2": "K", "M3": "Mn", "Support": "MgO",
    "Temp. (℃)": 800, "CH4/O2 (mol/mol)": 2.0, "Total flow (mL/min)": 10.0, "PAr (atm)": 0.15
}

# 3. Preprocess input
encoded_data = []
for col in ["M1", "M2", "M3", "Support"]:
    encoded_data.append(le_dict[col].transform([sample_data[col]])[0])

features = encoded_data + [sample_data["Temp. (℃)"], sample_data["CH4/O2 (mol/mol)"], 
                           sample_data["Total flow (mL/min)"], sample_data["PAr (atm)"]]

# 4. Predict
preds = model.predict([features], quantiles=[0.05, 0.50, 0.95])
q05, q50, q95 = preds[0]

# 5. Output uncertainty analysis
uncertainty = q95 - q05
print(f"Prediction Analysis:")
print(f"  Mean Expected Yield: {q50:.2f}%")
print(f"  Uncertainty Interval (90% Confidence): {q05:.2f}% to {q95:.2f}%")
print(f"  Confidence Level (Interval Width): {uncertainty:.2f}")

if uncertainty < 5.0:
    print("Status: SAFE - High confidence in this condition.")
else:
    print("Status: CAUTION - Model is uncertain. More data needed for this condition.")
