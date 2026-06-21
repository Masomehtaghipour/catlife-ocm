## 🚀 Live Demo

Try the interactive dashboard here: **[catlife-ocm-demo](https://catlife-ocm-empqkdqkwrcjveknqpycni.streamlit.app/)**

---
# CatLife OCM

ML models for Oxidative Coupling of Methane (OCM) with catalyst-aware features.

## 1. Dataset

We use a cleaned OCM dataset (`ocm_291_clean.csv`) with 291 experimental data points.

## 2. Features

- Temperature (℃)
- CH4/O2 ratio (mol/mol)
- Total flow (mL/min)
- PAr (atm)
- Catalyst composition: M1, M2, M3, Support (one-hot encoded)

## 3. Target

- C2 yield (%)

## 4. Empirical Results

### 4.1 Baseline model (operational features only)

This model uses only basic operational conditions (temperature, CH4/O2 ratio, total flow, PAr) without any catalyst identity.

* **R² Score:** -0.196
* **RMSE:** 3.83

### 4.2 Catalyst-aware model (with M1/M2/M3/Support)

This model extends the baseline by adding one-hot-encoded catalyst composition (M1, M2, M3, Support) on top of the same operational features.

* **n_samples:** 291
* **n_features:** 86
* **R² Score:** 0.152
* **RMSE:** 3.22

Compared to the baseline, the catalyst-aware model improves R² from -0.196 to 0.152 and reduces RMSE from 3.83 to 3.22.

## 5. Training Script

The baseline model is trained with:

```bash
python3 train_baseline.py
```

The catalyst-aware model is trained with:

```bash
python3 train_advanced.py
```

The trained catalyst-aware model is saved to:

```text
models/ocm_with_catalyst.pkl
```
