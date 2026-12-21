from pathlib import Path
from typing import Union
import math
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="Insurance Fraud Detection API",
    description="API for predicting vehicle and health insurance claim fraud risks.",
    version="1.0.0",
)

BASE_DIR = Path(__file__).resolve().parent

# Paths to models
VEHICLE_MODEL_PATH = BASE_DIR / "vehicle_fraud_model.pkl"
HEALTH_MODEL_PATH = BASE_DIR / "health_fraud_model.pkl"

# Load models on application startup
vehicle_model = None
health_model = None
model_load_errors: dict[str, str] = {}

if VEHICLE_MODEL_PATH.exists():
    try:
        vehicle_model = joblib.load(VEHICLE_MODEL_PATH)
    except Exception as exc:
        model_load_errors["vehicle"] = str(exc)

if HEALTH_MODEL_PATH.exists():
    try:
        health_model = joblib.load(HEALTH_MODEL_PATH)
    except Exception as exc:
        model_load_errors["health"] = str(exc)


class VehicleClaimInput(BaseModel):
    PastNumberOfClaims: Union[str, int, float]
    Days_Policy_Claim: Union[str, int, float]
    AgeOfVehicle: Union[str, int, float]
    DriverRating: Union[int, float]
    PoliceReportFiled: Union[str, int, float, bool]
    WitnessPresent: Union[str, int, float, bool]
    VehiclePrice: Union[str, int, float]
    Age: Union[int, float]
    Fault: Union[str, int, float]
    AddressChange_Claim: Union[str, int, float]

    model_config = {
        "json_schema_extra": {
            "example": {
                "PastNumberOfClaims": "none",
                "Days_Policy_Claim": "more than 30",
                "AgeOfVehicle": "7 years",
                "DriverRating": 1,
                "PoliceReportFiled": "No",
                "WitnessPresent": "No",
                "VehiclePrice": "30000 to 39000",
                "Age": 46,
                "Fault": "policy holder",
                "AddressChange_Claim": "no change",
            }
        }
    }


class HealthClaimInput(BaseModel):
    total_claims_count: Union[int, float]
    average_claim_amount: Union[int, float]
    unique_patients_count: Union[int, float]

    model_config = {
        "json_schema_extra": {
            "example": {
                "total_claims_count": 10,
                "average_claim_amount": 1500.0,
                "unique_patients_count": 5,
            }
        }
    }


def validate_and_preprocess_vehicle_input(data: dict) -> pd.DataFrame:
    categorical_options = {
        "PastNumberOfClaims": ["none", "1", "2 to 4", "more than 4"],
        "Days_Policy_Claim": ["none", "8 to 15", "15 to 30", "more than 30"],
        "AgeOfVehicle": [
            "new",
            "2 years",
            "3 years",
            "4 years",
            "5 years",
            "6 years",
            "7 years",
            "more than 7",
        ],
        "PoliceReportFiled": ["No", "Yes"],
        "WitnessPresent": ["No", "Yes"],
        "VehiclePrice": [
            "less than 20000",
            "20000 to 29000",
            "30000 to 39000",
            "40000 to 59000",
            "60000 to 69000",
            "more than 69000",
        ],
        "Fault": ["policy holder", "third party"],
        "AddressChange_Claim": [
            "no change",
            "under 6 months",
            "1 year",
            "2 to 3 years",
            "4 to 8 years",
            "more than 8 years",
        ],
    }

    # Validate categorical text fields — only exact string matches (case-insensitive) accepted
    for field, valid_options in categorical_options.items():
        val = data.get(field)
        if val is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Field '{field}' is required. "
                    f"Valid options are: {valid_options}"
                ),
            )

        # Normalise to string for comparison
        if isinstance(val, bool):
            val_str = "Yes" if val else "No"
        else:
            val_str = str(val).strip()

        # Case-insensitive exact-match check against training values
        allowed_lowercase = {opt.lower(): opt for opt in valid_options}
        if val_str.lower() not in allowed_lowercase:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid value '{val}' for field '{field}'. "
                    f"Valid options are: {valid_options}"
                ),
            )

    # Validate numeric fields
    for num_field in ["Age", "DriverRating"]:
        val = data.get(num_field)
        if val is None:
            raise HTTPException(status_code=400, detail=f"Field '{num_field}' is required.")
        try:
            float_val = float(val)
            if not math.isfinite(float_val) or float_val < 0:
                raise HTTPException(
                    status_code=400, detail=f"Field '{num_field}' must be a non-negative number."
                )
        except (ValueError, TypeError):
            raise HTTPException(
                status_code=400, detail=f"Field '{num_field}' must be a valid number."
            )

    # Encoding logic
    binary_map = {"no": 0, "yes": 1, "false": 0, "true": 1, "0": 0, "1": 1}
    label_maps = {
        "Fault": {"policy holder": 0, "third party": 1},
        "AddressChange_Claim": {
            "no change": 0,
            "under 6 months": 1,
            "1 year": 2,
            "2 to 3 years": 3,
            "4 to 8 years": 4,
            "more than 8 years": 5,
        },
        "PastNumberOfClaims": {"none": 0, "1": 1, "2 to 4": 2, "more than 4": 3},
        "Days_Policy_Claim": {"none": 0, "8 to 15": 1, "15 to 30": 2, "more than 30": 3},
        "AgeOfVehicle": {
            "new": 0,
            "2 years": 1,
            "3 years": 2,
            "4 years": 3,
            "5 years": 4,
            "6 years": 5,
            "7 years": 6,
            "more than 7": 7,
        },
        "VehiclePrice": {
            "less than 20000": 0,
            "20000 to 29000": 1,
            "30000 to 39000": 2,
            "40000 to 59000": 3,
            "60000 to 69000": 4,
            "more than 69000": 5,
        },
    }

    feature_order = [
        "PastNumberOfClaims",
        "Days_Policy_Claim",
        "AgeOfVehicle",
        "DriverRating",
        "PoliceReportFiled",
        "WitnessPresent",
        "VehiclePrice",
        "Age",
        "Fault",
        "AddressChange_Claim",
    ]

    processed = {}
    for key in feature_order:
        val = data.get(key)
        if key in ["PoliceReportFiled", "WitnessPresent"]:
            if isinstance(val, bool):
                processed[key] = 1 if val else 0
            else:
                str_val = str(val).strip().lower()
                # Validation has already confirmed the value is valid
                processed[key] = binary_map[str_val]
        elif key in label_maps:
            str_val = str(val).strip().lower()
            # Validation has already confirmed the value is in the map
            processed[key] = label_maps[key][str_val]
        else:
            processed[key] = float(val)

    return pd.DataFrame([processed])[feature_order]


@app.get("/")
def read_root():
    return {"status": "Fraud detection API running"}


@app.get("/health")
def read_health():
    return {
        "status": "healthy" if not model_load_errors else "degraded",
        "vehicle_model_loaded": vehicle_model is not None,
        "health_model_loaded": health_model is not None,
        "model_load_errors": model_load_errors,
    }


@app.post("/predict/vehicle")
def predict_vehicle(payload: VehicleClaimInput):
    if vehicle_model is None:
        raise HTTPException(status_code=500, detail="Vehicle fraud model is not loaded.")

    input_df = validate_and_preprocess_vehicle_input(payload.model_dump())
    risk_score = float(vehicle_model.predict_proba(input_df)[:, 1][0])
    risk_percent = risk_score * 100.0

    return {
        "risk_score": round(risk_score, 4),
        "risk_percent": round(risk_percent, 2),
    }


@app.post("/predict/health")
def predict_health(payload: HealthClaimInput):
    if health_model is None:
        raise HTTPException(status_code=500, detail="Health fraud model is not loaded.")

    for field, val in [
        ("total_claims_count", payload.total_claims_count),
        ("average_claim_amount", payload.average_claim_amount),
        ("unique_patients_count", payload.unique_patients_count),
    ]:
        if val is None:
            raise HTTPException(status_code=400, detail=f"Field '{field}' is required.")
        try:
            num_val = float(val)
            if not math.isfinite(num_val) or num_val < 0:
                raise HTTPException(
                    status_code=400, detail=f"Field '{field}' must be a non-negative number."
                )
        except (ValueError, TypeError):
            raise HTTPException(
                status_code=400, detail=f"Field '{field}' must be a valid number."
            )

    input_data = pd.DataFrame([{
        "total_claims_count": float(payload.total_claims_count),
        "average_claim_amount": float(payload.average_claim_amount),
        "unique_patients_count": float(payload.unique_patients_count),
    }])[["total_claims_count", "average_claim_amount", "unique_patients_count"]]

    risk_score = float(health_model.predict_proba(input_data)[:, 1][0])
    risk_percent = risk_score * 100.0

    return {
        "risk_score": round(risk_score, 4),
        "risk_percent": round(risk_percent, 2),
    }
