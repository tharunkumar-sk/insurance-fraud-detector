# Multi-Insurance Claim Fraud Detection Platform

This project provides a FastAPI scoring backend and a Streamlit dashboard for
vehicle and health insurance claim fraud risk analysis. Existing trained model
files and datasets are used as-is; the models are not retrained by the app.

## Setup

Use the existing virtual environment from the project directory:

```powershell
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The dependency set pins NumPy below the Numba incompatibility boundary while
keeping SHAP, XGBoost, scikit-learn, pandas, FastAPI, and Streamlit compatible.

## Run both services

Double-click [run.bat](./run.bat), or run it from PowerShell:

```powershell
.\run.bat
```

The script starts:

- FastAPI: http://127.0.0.1:8000
- API docs: http://127.0.0.1:8000/docs
- Streamlit dashboard: http://localhost:8501

The dashboard sends each uploaded row to the FastAPI backend. Failed rows are
reported with `prediction_status=failed` and are excluded from both the high
risk and genuine-claim classifications; they are never silently treated as
genuine.

## Sample datasets

- `data/testing/vehicle_test_sample.csv` — expected 25 rows, threshold 0.2
- `data/testing/health_test_sample.csv` — expected 25 rows, threshold 0.3

Thresholds are loaded from `vehicle_model_config.json` and
`health_model_config.json`; they are not hardcoded in the dashboard.

## API examples

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Vehicle and health prediction endpoints are available at
`/predict/vehicle` and `/predict/health` respectively. See `/docs` for the
request schemas.
