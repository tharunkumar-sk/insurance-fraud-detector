from pathlib import Path
import json

import joblib
import requests
import pandas as pd
import streamlit as st
import altair as alt
from faker import Faker
import shap
import numpy as np

API_BASE_URL = "http://127.0.0.1:8000"


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

MODEL_CONFIG = {
    "Vehicle": {
        "model_path": BASE_DIR / "vehicle_fraud_model.pkl",
        "config_path": BASE_DIR / "vehicle_model_config.json",
        "required_columns": [
            "PolicyNumber",
            "policy_type",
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
        ],
        "numeric_columns": [
            "PolicyNumber",
            "policy_type",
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
        ],
        "column_order": [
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
        ],
    },
    "Health": {
        "model_path": BASE_DIR / "health_fraud_model.pkl",
        "config_path": BASE_DIR / "health_model_config.json",
        "required_columns": ["total_claims_count", "average_claim_amount", "unique_patients_count"],
        "numeric_columns": ["total_claims_count", "average_claim_amount", "unique_patients_count"],
        "column_order": ["total_claims_count", "average_claim_amount", "unique_patients_count"],
    },
}


def load_threshold(config_path: Path) -> float:
    with open(config_path, "r", encoding="utf-8") as config_file:
        return float(json.load(config_file)["threshold"])


def load_uploaded_data(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile) -> pd.DataFrame:
    return pd.read_csv(uploaded_file)


def build_claimant_name(policy_number: object) -> str:
    fake = Faker()
    try:
        seed_value = int(float(policy_number))
    except (TypeError, ValueError):
        seed_value = sum(ord(character) for character in str(policy_number))
    fake.seed_instance(seed_value)
    return fake.name()


def prepare_vehicle_frame(data_frame: pd.DataFrame) -> pd.DataFrame:
    """Attach metadata columns (PolicyNumber, ClaimantName) and coerce numerics.

    Raw categorical string values are deliberately preserved so they can be
    sent as-is to the /predict/vehicle API endpoint.
    """
    vehicle_df = data_frame.copy()

    if "policy_type" not in vehicle_df.columns:
        vehicle_df["policy_type"] = "vehicle"

    if "PolicyNumber" not in vehicle_df.columns:
        vehicle_df["PolicyNumber"] = range(1, len(vehicle_df) + 1)

    vehicle_df["ClaimantName"] = vehicle_df["PolicyNumber"].apply(build_claimant_name)
    vehicle_df["PolicyNumber"] = pd.to_numeric(vehicle_df["PolicyNumber"], errors="coerce").fillna(0).astype(int)

    # Coerce purely numeric fields; leave categoricals as strings
    for column in ["Age", "DriverRating"]:
        if column in vehicle_df.columns:
            vehicle_df[column] = pd.to_numeric(vehicle_df[column], errors="coerce").fillna(0)

    return vehicle_df


def encode_vehicle_frame(vehicle_df: pd.DataFrame) -> pd.DataFrame:
    """Produce the integer-encoded feature matrix required by the SHAP explainer.

    This mirrors the encoding logic inside the API's validate_and_preprocess
    function, applied to the whole DataFrame at once for batch SHAP use.
    """
    encoded = vehicle_df.copy()

    binary_map = {"no": 0, "yes": 1, "false": 0, "true": 1}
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
            "new": 0, "2 years": 1, "3 years": 2, "4 years": 3,
            "5 years": 4, "6 years": 5, "7 years": 6, "more than 7": 7,
        },
        "VehiclePrice": {
            "less than 20000": 0, "20000 to 29000": 1, "30000 to 39000": 2,
            "40000 to 59000": 3, "60000 to 69000": 4, "more than 69000": 5,
        },
    }

    for column in encoded.columns:
        if column in ["PoliceReportFiled", "WitnessPresent"]:
            normalized = encoded[column].astype(str).str.strip().str.lower()
            encoded[column] = normalized.map(binary_map).fillna(
                pd.to_numeric(encoded[column], errors="coerce")
            ).fillna(0).astype(int)
        elif column in label_maps:
            normalized = encoded[column].astype(str).str.strip().str.lower()
            encoded[column] = normalized.map(label_maps[column]).fillna(
                pd.to_numeric(encoded[column], errors="coerce")
            ).fillna(0)

    return encoded


def prepare_health_frame(data_frame: pd.DataFrame) -> pd.DataFrame:
    health_df = data_frame.copy()
    if "Provider" not in health_df.columns:
        health_df["Provider"] = [f"Provider_{index + 1}" for index in range(len(health_df))]
    health_df["ClaimantName"] = health_df["Provider"].apply(build_claimant_name)
    if "fraud_label" in health_df.columns:
        health_df = health_df.drop(columns=["fraud_label"])
    for column in ["total_claims_count", "average_claim_amount", "unique_patients_count"]:
        health_df[column] = pd.to_numeric(health_df[column], errors="coerce")
    return health_df


def score_via_api(
    processed: pd.DataFrame,
    column_order: list[str],
    endpoint: str,
    threshold: float,
) -> pd.DataFrame:
    """POST each row to the FastAPI backend and collect risk_score values.

    Rows that fail validation or encounter network errors remain unscored.
    They are never converted into a genuine-claim prediction.
    """
    scores: list[float] = []
    errors: list[str] = []
    url = f"{API_BASE_URL}{endpoint}"

    total = len(processed)
    progress = st.progress(0, text="Scoring rows via API") if total else None

    for i, (_, row) in enumerate(processed.iterrows()):
        payload = {col: row[col] for col in column_order if col in row.index}
        # Coerce numpy scalars to plain Python types for JSON serialisation
        payload = {k: (v.item() if hasattr(v, "item") else v) for k, v in payload.items()}
        try:
            response = requests.post(url, json=payload, timeout=10)
            if response.status_code == 200:
                scores.append(float(response.json()["risk_score"]))
                errors.append("")
            else:
                try:
                    detail = response.json().get("detail", response.text)
                except ValueError:
                    detail = response.text
                scores.append(np.nan)
                errors.append(str(detail))
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            scores.append(np.nan)
            errors.append(str(exc))
        if progress is not None:
            progress.progress((i + 1) / total, text=f"Scoring row {i + 1} / {total}")

    if progress is not None:
        progress.empty()

    scored = processed.copy()
    scored["risk_score"] = scores
    scored["api_error"] = errors
    scored["prediction_status"] = np.where(scored["api_error"].eq(""), "scored", "failed")
    scored["predicted_fraud"] = pd.Series(pd.NA, index=scored.index, dtype="Int64")
    valid_mask = scored["prediction_status"].eq("scored")
    scored.loc[valid_mask, "predicted_fraud"] = (
        scored.loc[valid_mask, "risk_score"] >= threshold
    ).astype(int)
    return scored.sort_values("risk_score", ascending=False)


def positive_class_shap_values(raw_shap_values: object, feature_count: int) -> np.ndarray:
    """Normalize SHAP's list, Explanation, and multi-output array formats."""
    if hasattr(raw_shap_values, "values"):
        raw_shap_values = raw_shap_values.values
    if isinstance(raw_shap_values, list):
        raw_shap_values = raw_shap_values[1 if len(raw_shap_values) > 1 else 0]

    values = np.asarray(raw_shap_values)
    if values.ndim == 3:
        if values.shape[-1] == 2 and values.shape[1] == feature_count:
            values = values[0, :, 1]
        elif values.shape[1] == 2 and values.shape[2] == feature_count:
            values = values[0, 1, :]
        else:
            values = values[0, :, 0]
    elif values.ndim == 2:
        values = values[0] if values.shape[0] == 1 else values[:, 0]
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size != feature_count:
        raise ValueError(f"SHAP returned {values.size} values for {feature_count} features.")
    return values


def format_risk_percentage(value: float) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value * 100:.1f}%"


def risk_label(value: float, threshold: float) -> str:
    return "High Risk" if value >= threshold else "Genuine"


def risk_color(value: float, threshold: float) -> str:
    return "#d32f2f" if value >= threshold else "#2e7d32"


def display_name_for_id(scored_df: pd.DataFrame, id_column: str, id_value: str) -> str:
    match = scored_df[scored_df[id_column].astype(str) == str(id_value)]
    if match.empty:
        return str(id_value)
    return f"{id_value} - {match.iloc[0]['ClaimantName']}"


VEHICLE_VALUE_LOOKUP = {
    "PastNumberOfClaims": {
        0: "no prior claims",
        1: "one prior claim",
        2: "two to four prior claims",
        3: "more than four prior claims",
    },
    "Days_Policy_Claim": {
        0: "no filing delay",
        1: "a claim filed 8 to 15 days after the policy event",
        2: "a claim filed 15 to 30 days after the policy event",
        3: "a claim filed more than 30 days after the policy event",
    },
    "AgeOfVehicle": {
        0: "a new vehicle",
        1: "a vehicle that is about 2 years old",
        2: "a vehicle that is about 3 years old",
        3: "a vehicle that is about 4 years old",
        4: "a vehicle that is about 5 years old",
        5: "a vehicle that is about 6 years old",
        6: "a vehicle that is about 7 years old",
        7: "a vehicle older than 7 years",
    },
    "VehiclePrice": {
        0: "a vehicle valued at less than 20,000",
        1: "a vehicle valued between 20,000 and 29,000",
        2: "a vehicle valued between 30,000 and 39,000",
        3: "a vehicle valued between 40,000 and 59,000",
        4: "a vehicle valued between 60,000 and 69,000",
        5: "a vehicle valued above 69,000",
    },
    "PoliceReportFiled": {0: "no police report", 1: "a filed police report"},
    "WitnessPresent": {0: "no witness statement", 1: "a witness statement on file"},
    "Fault": {0: "the policyholder at fault", 1: "the third party at fault"},
    "AddressChange_Claim": {
        0: "no recent address change",
        1: "an address change within the last 6 months",
        2: "an address change within the last year",
        3: "an address change 2 to 3 years ago",
        4: "an address change 4 to 8 years ago",
        5: "an address change more than 8 years ago",
    },
}


def _numeric_value(feature_value: object) -> float:
    return pd.to_numeric(pd.Series([feature_value]), errors="coerce").iloc[0]


def _format_vehicle_feature_value(feature_name: str, feature_value: object) -> str:
    numeric_value = _numeric_value(feature_value)

    if feature_name == "PastNumberOfClaims":
        if pd.isna(numeric_value):
            return "an unknown number of prior claims"
        claim_count = int(numeric_value)
        if claim_count <= 0:
            return "no prior claims"
        if claim_count == 1:
            return "one prior claim"
        if claim_count == 2:
            return "two to four prior claims"
        return "more than four prior claims"
    if feature_name == "Age":
        if pd.isna(numeric_value):
            return "an unknown driver age"
        return f"a driver age of {int(numeric_value)} years"
    if feature_name == "DriverRating":
        if pd.isna(numeric_value):
            return "an unknown driver rating"
        return f"a driver rating of {numeric_value:g}"
    if feature_name in VEHICLE_VALUE_LOOKUP:
        return VEHICLE_VALUE_LOOKUP[feature_name].get(int(numeric_value), f"an unspecified {feature_name.replace('_', ' ').lower()}")

    return feature_name.replace("_", " ").lower()


def _format_health_feature_value(feature_name: str, feature_value: object) -> str:
    numeric_value = _numeric_value(feature_value)

    if feature_name == "total_claims_count":
        if pd.isna(numeric_value):
            return "an unknown claim count"
        claim_count = int(numeric_value)
        if claim_count <= 0:
            return "no recorded claims"
        if claim_count == 1:
            return "one recorded claim"
        return f"{claim_count} recorded claims"
    if feature_name == "average_claim_amount":
        if pd.isna(numeric_value):
            return "an unknown average claim amount"
        return f"an average claim amount of {numeric_value:g}"
    if feature_name == "unique_patients_count":
        if pd.isna(numeric_value):
            return "an unknown number of unique patients"
        patient_count = int(numeric_value)
        if patient_count <= 1:
            return "one unique patient"
        return f"{patient_count} unique patients"

    return feature_name.replace("_", " ").lower()


def explain_feature(feature_name: str, feature_value: object, shap_value: float, insurance_type: str) -> str:
    is_increasing = shap_value > 0
    direction_phrase = "increased risk" if is_increasing else "decreased risk"

    if insurance_type == "Vehicle":
        value_text = _format_vehicle_feature_value(feature_name, feature_value)
        reason_lookup = {
            "PastNumberOfClaims": {
                "no prior claims": "This is one of the claimant's first claims, which the model found statistically associated with fraud in this dataset.",
                "one prior claim": "The claimant has only a small claim history, which the model used as a reference pattern when scoring fraud risk.",
                "two to four prior claims": "The claimant has a moderate claim history, which the model learned can attract additional scrutiny.",
                "more than four prior claims": "The claimant has a long claim history, a pattern that often drew more scrutiny in the training data.",
            },
            "Days_Policy_Claim": {
                "no filing delay": "The claim was filed without delay, which the model treated as a less suspicious timing pattern.",
                "a claim filed 8 to 15 days after the policy event": "The claim was filed shortly after the policy event, a timing pattern that can warrant closer review.",
                "a claim filed 15 to 30 days after the policy event": "The claim was filed after a noticeable delay, which the model found more suspicious than immediate filing.",
                "a claim filed more than 30 days after the policy event": "The claim was filed a long time after the incident, which the model often associated with higher fraud risk.",
            },
            "AgeOfVehicle": {
                "a new vehicle": "Newer vehicles usually have simpler repair histories, which the model treated as less suspicious.",
                "a vehicle that is about 2 years old": "A relatively new vehicle usually has a lower fraud signal in this dataset.",
                "a vehicle that is about 3 years old": "A mid-age vehicle can still draw attention because repair costs may be harder to verify.",
                "a vehicle that is about 4 years old": "A mid-age vehicle can create a higher scrutiny pattern in the model's training data.",
                "a vehicle that is about 5 years old": "An older vehicle can be harder to value consistently, which sometimes raised fraud scrutiny.",
                "a vehicle that is about 6 years old": "An older vehicle often required more verification, which the model linked to higher scrutiny.",
                "a vehicle that is about 7 years old": "An aging vehicle can be more difficult to verify accurately, which the model associated with increased review.",
                "a vehicle older than 7 years": "An older vehicle can make valuation and repair verification less straightforward, which raised scrutiny in the model.",
            },
            "VehiclePrice": {
                "a vehicle valued at less than 20,000": "The claimed vehicle value is relatively low, which usually drew less scrutiny.",
                "a vehicle valued between 20,000 and 29,000": "The claimed vehicle value is still fairly modest, which the model treated as less suspicious.",
                "a vehicle valued between 30,000 and 39,000": "The claimed vehicle value sits in a mid-range band, which can raise some scrutiny.",
                "a vehicle valued between 40,000 and 59,000": "The claimed vehicle value is above the lower bands, which tends to increase scrutiny.",
                "a vehicle valued between 60,000 and 69,000": "The claimed vehicle value is high enough to warrant closer review in the model.",
                "a vehicle valued above 69,000": "The claimed vehicle value is higher than average, which increases scrutiny.",
            },
            "PoliceReportFiled": {
                "no police report": "There is no police report on file, which can make the claim harder to verify.",
                "a filed police report": "A police report was filed, which usually supports the claim with extra documentation.",
            },
            "WitnessPresent": {
                "no witness statement": "There is no witness statement, which can limit independent confirmation of the incident.",
                "a witness statement on file": "A witness statement is available, which gives the claim additional support.",
            },
            "the policyholder at fault": {
                "the policyholder at fault": "The policyholder was found at fault for the incident, a pattern linked to higher fraud risk.",
            },
            "the third party at fault": {
                "the third party at fault": "The incident appears to involve the other party, which the model often treated as a less suspicious pattern.",
            },
            "AddressChange_Claim": {
                "no recent address change": "The address history appears stable, which the model often associated with lower risk.",
                "an address change within the last 6 months": "The policyholder's address was changed shortly before filing this claim, a common fraud indicator.",
                "an address change within the last year": "The address was updated fairly recently, which can make the claim easier to scrutinize.",
                "an address change 2 to 3 years ago": "The address change is not recent, but the model still considered the history when scoring risk.",
                "an address change 4 to 8 years ago": "The address history is older and less suspicious, which usually lowers concern.",
                "an address change more than 8 years ago": "The address history is long-standing and stable, which the model generally treated as lower risk.",
            },
            "Age": {
                "a driver age of 18 years": "Younger drivers can be harder to benchmark in fraud models, which may increase scrutiny.",
                "a driver age of 25 years": "The driver's age sits in a common adult range, which the model used as a baseline.",
                "a driver age of 50 years": "The driver's age is in an established range, which the model often treated as more routine.",
                "a driver age of 65 years": "The driver's age is higher, which can sometimes correlate with different claim patterns.",
            },
            "DriverRating": {
                "a driver rating of 0": "A lower driver rating can indicate a weaker driving history, which the model associated with more risk.",
                "a driver rating of 1": "A low driver rating often triggered more scrutiny in the training data.",
                "a driver rating of 2": "A mid-level driver rating created a moderate risk signal in the model.",
                "a driver rating of 3": "A stronger driver rating usually lowers concern in the model.",
                "a driver rating of 4": "A higher driver rating is typically a reassuring signal, which reduced concern.",
            },
        }

        reason = reason_lookup.get(feature_name, {}).get(value_text)
        if reason is None:
            reason = f"The claim shows {value_text}, which the model used when assessing fraud risk."
    else:
        value_text = _format_health_feature_value(feature_name, feature_value)
        reason_lookup = {
            "total_claims_count": {
                "no recorded claims": "This provider has no prior claim volume in the current record, which the model treats as limited history.",
                "one recorded claim": "This provider has only one recorded claim, which the model treats as a small claim history.",
                "2 recorded claims": "This provider has multiple recorded claims, which can raise scrutiny in the model.",
            },
            "average_claim_amount": {
                "an average claim amount of 0": "The claim amount is very low, which usually lowers scrutiny.",
            },
            "unique_patients_count": {
                "one unique patient": "The claim involves only one patient, which the model treats as a simpler pattern.",
            },
        }

        reason = reason_lookup.get(feature_name, {}).get(value_text)
        if reason is None:
            if feature_name == "total_claims_count":
                reason = "This claim volume helped the model distinguish between routine billing and suspicious patterns."
            elif feature_name == "average_claim_amount":
                reason = "The average amount helps the model identify unusually large billing patterns."
            elif feature_name == "unique_patients_count":
                reason = "The number of unique patients helps the model identify whether the claim pattern looks concentrated or unusual."
            else:
                reason = f"The claim shows {value_text}, which the model used when assessing fraud risk."

    return f"{value_text.capitalize() if value_text and value_text[0].islower() else value_text}. {reason} This {direction_phrase}."


import html as html_lib


def shap_factor_details(
    row_features: pd.DataFrame,
    shap_values: np.ndarray,
    insurance_type: str,
    top_n: int = 3,
) -> list[dict[str, object]]:
    """Return top contributing SHAP features with direction and plain-language explanation."""
    row = row_features.iloc[0]
    top_indices = np.argsort(np.abs(shap_values))[::-1][:top_n]
    details: list[dict[str, object]] = []

    for index in top_indices:
        feature_name = row_features.columns[index]
        shap_val = float(shap_values[index])
        details.append(
            {
                "feature": feature_name,
                "shap_value": shap_val,
                "is_increasing": shap_val > 0,
                "sentence": explain_feature(feature_name, row[feature_name], shap_val, insurance_type),
            }
        )
    return details


def shap_sentences(
    row_features: pd.DataFrame,
    shap_values: np.ndarray,
    insurance_type: str,
    top_n: int = 3,
) -> list[str]:
    return [item["sentence"] for item in shap_factor_details(row_features, shap_values, insurance_type, top_n)]


SAMPLE_DATA_PATHS = {
    "Vehicle": DATA_DIR / "testing" / "vehicle_test_sample.csv",
    "Health": DATA_DIR / "testing" / "health_test_sample.csv",
}

st.set_page_config(
    page_title="FraudLens AI · Insurance Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at top right, #EEF2FF 0%, #F4F6FB 45%, #F8FAFC 100%);
    }

    /* Clean chrome */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        padding-top: 3.6rem !important;
        padding-bottom: 3rem;
        max-width: 1380px;
    }

    /* Dark Executive Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B1120 0%, #111827 60%, #1E293B 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }

    [data-testid="stSidebar"] * {
        color: #E2E8F0;
    }

    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stRadio label {
        color: #94A3B8 !important;
        font-weight: 600;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: rgba(30, 41, 59, 0.85) !important;
        border: 1px solid rgba(148, 163, 184, 0.25) !important;
        border-radius: 0.65rem !important;
        color: #F8FAFC !important;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] svg {
        fill: #CBD5E1 !important;
    }

    [data-testid="stSidebar"] .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%);
        color: #FFFFFF !important;
        border: none;
        border-radius: 0.65rem;
        padding: 0.55rem 0.9rem;
        font-weight: 600;
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.28);
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }

    [data-testid="stSidebar"] .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 22px rgba(37, 99, 235, 0.38);
    }

    [data-testid="stSidebar"] [data-testid="stExpander"] {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 0.75rem;
    }

    /* Sidebar custom info card */
    .sidebar-brand {
        padding: 0.35rem 0 1rem 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.15);
        margin-bottom: 1rem;
    }

    .sidebar-brand-title {
        font-size: 1.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #FFFFFF !important;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    .sidebar-brand-sub {
        font-size: 0.76rem;
        color: #94A3B8 !important;
        margin-top: 0.2rem;
    }

    .sidebar-status-card {
        background: rgba(30, 41, 59, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 0.75rem;
        padding: 0.85rem 0.95rem;
        margin: 0.85rem 0;
    }

    .sidebar-status-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.82rem;
        margin: 0.3rem 0;
    }

    .sidebar-status-label {
        color: #94A3B8 !important;
    }

    .sidebar-status-val {
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
        color: #F8FAFC !important;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 52%, #1D4ED8 100%);
        border-radius: 1.15rem;
        padding: 1.65rem 2rem;
        color: #FFFFFF;
        box-shadow: 0 18px 38px rgba(15, 23, 42, 0.14);
        margin-bottom: 1.25rem;
        position: relative;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }

    .hero-banner::after {
        content: "";
        position: absolute;
        top: -40%;
        right: -8%;
        width: 320px;
        height: 320px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(96, 165, 250, 0.25) 0%, rgba(96, 165, 250, 0) 70%);
        pointer-events: none;
    }

    .hero-pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-bottom: 0.7rem;
    }

    .hero-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.2);
        color: #E0F2FE;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
    }

    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.2;
        color: #FFFFFF;
    }

    .hero-subtitle {
        font-size: 0.96rem;
        color: #CBD5E1;
        margin: 0.45rem 0 0 0;
        max-width: 720px;
    }

    /* Landing Stream Cards */
    .stream-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 1.1rem;
        padding: 1.5rem 1.6rem 1.25rem 1.6rem;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
        margin-bottom: 0.75rem;
        min-height: 225px;
    }

    .stream-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 18px 36px rgba(37, 99, 235, 0.1);
        border-color: #93C5FD;
    }

    .stream-icon-badge {
        width: 52px;
        height: 52px;
        border-radius: 0.9rem;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1.65rem;
        margin-bottom: 0.85rem;
    }

    .stream-icon-vehicle {
        background: linear-gradient(135deg, #DBEAFE 0%, #EFF6FF 100%);
        border: 1px solid #BFDBFE;
    }

    .stream-icon-health {
        background: linear-gradient(135deg, #D1FAE5 0%, #ECFDF5 100%);
        border: 1px solid #A7F3D0;
    }

    .stream-title {
        font-size: 1.22rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.35rem 0;
    }

    .stream-desc {
        font-size: 0.9rem;
        color: #475569;
        line-height: 1.5;
        margin: 0 0 0.95rem 0;
    }

    .stream-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }

    .stream-tag {
        background: #F1F5F9;
        color: #334155;
        border: 1px solid #E2E8F0;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
    }

    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 1rem;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.04);
        position: relative;
        overflow: hidden;
        min-height: 126px;
    }

    .kpi-accent {
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
    }

    .kpi-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }

    .kpi-value {
        font-size: clamp(1.45rem, 2.0vw, 1.95rem);
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
        letter-spacing: -0.02em;
        white-space: nowrap;
    }

    .kpi-sub {
        font-size: 0.8rem;
        color: #64748B;
        margin-top: 0.35rem;
    }

    /* Section & Upload Card */
    .section-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0.25rem 0 0.75rem 0;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }

    /* Styled File Uploader */
    [data-testid="stFileUploader"] {
        background: #FFFFFF;
        border: 1.5px dashed #CBD5E1;
        border-radius: 1rem;
        padding: 0.75rem 1rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.03);
    }

    [data-testid="stFileUploader"]:hover {
        border-color: #3B82F6;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: #E2E8F0;
        padding: 0.32rem;
        border-radius: 0.8rem;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 0.6rem;
        padding: 0.48rem 1rem;
        font-weight: 600;
        color: #475569;
    }

    .stTabs [aria-selected="true"] {
        background: #FFFFFF !important;
        color: #0F172A !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
    }

    /* Risk Gauge Card */
    .risk-gauge-card {
        border-radius: 1rem;
        padding: 1.35rem 1.5rem;
        color: #FFFFFF;
        box-shadow: 0 12px 26px rgba(15, 23, 42, 0.12);
    }

    .risk-gauge-high {
        background: linear-gradient(135deg, #991B1B 0%, #DC2626 55%, #EF4444 100%);
    }

    .risk-gauge-low {
        background: linear-gradient(135deg, #065F46 0%, #059669 55%, #10B981 100%);
    }

    .risk-gauge-bar-track {
        width: 100%;
        height: 10px;
        background: rgba(255, 255, 255, 0.25);
        border-radius: 999px;
        overflow: hidden;
        margin-top: 0.85rem;
    }

    .risk-gauge-bar-fill {
        height: 100%;
        background: #FFFFFF;
        border-radius: 999px;
    }

    /* Claimant Info Card */
    .claimant-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 1rem;
        padding: 1.15rem 1.25rem;
        height: 100%;
    }

    .claimant-meta-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.15rem;
    }

    .claimant-meta-value {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.75rem;
    }

    /* SHAP Factor Cards */
    .shap-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left-width: 4px;
        border-radius: 0.85rem;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.03);
    }

    .shap-card-up {
        border-left-color: #EF4444;
    }

    .shap-card-down {
        border-left-color: #10B981;
    }

    .shap-card-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.45rem 0.65rem;
        margin-bottom: 0.42rem;
    }

    .shap-feature-name {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        font-weight: 600;
        color: #334155;
        overflow-wrap: anywhere;
    }

    .shap-badge {
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.2rem 0.62rem;
        border-radius: 999px;
        white-space: nowrap;
        flex-shrink: 0;
        display: inline-flex;
        align-items: center;
    }

    .shap-badge-up {
        background: #FEE2E2;
        color: #B91C1C;
    }

    .shap-badge-down {
        background: #D1FAE5;
        color: #047857;
    }

    .shap-text {
        font-size: 0.91rem;
        color: #1E293B;
        line-height: 1.48;
        margin: 0;
    }

    /* Primary action buttons on main canvas */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%);
        border: none;
        border-radius: 0.7rem;
        font-weight: 600;
        padding: 0.6rem 1.1rem;
        box-shadow: 0 8px 18px rgba(37, 99, 235, 0.22);
    }

    .stDownloadButton > button {
        border-radius: 0.65rem;
        font-weight: 600;
        border: 1px solid #CBD5E1;
        background: #FFFFFF;
        color: #0F172A;
    }

    .stDownloadButton > button:hover {
        border-color: #2563EB;
        color: #2563EB;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "selected_insurance_type" not in st.session_state:
    st.session_state.selected_insurance_type = None
if "sample_source_type" not in st.session_state:
    st.session_state.sample_source_type = None

if st.session_state.selected_insurance_type is None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-pill-row">
                <span class="hero-pill">🛡️ FraudLens AI</span>
                <span class="hero-pill">⚡ FastAPI Scoring Engine</span>
                <span class="hero-pill">🔍 SHAP Explainability</span>
            </div>
            <h1 class="hero-title">Multi-Insurance Claim Fraud Intelligence</h1>
            <p class="hero-subtitle">
                Upload claim batches for real-time XGBoost risk scoring, automated high-risk triage,
                and plain-language SHAP audit explanations across Vehicle and Health streams.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    vehicle_thresh = load_threshold(MODEL_CONFIG["Vehicle"]["config_path"])
    health_thresh = load_threshold(MODEL_CONFIG["Health"]["config_path"])

    col_v, col_h = st.columns(2, gap="large")
    with col_v:
        st.markdown(
            f"""
            <div class="stream-card">
                <div class="stream-icon-badge stream-icon-vehicle">🚗</div>
                <h3 class="stream-title">Vehicle Insurance Claims</h3>
                <p class="stream-desc">
                    Scores auto claims across policy tenure, prior claim history, driver profile,
                    vehicle valuation, fault attribution, police reports, and address changes.
                </p>
                <div class="stream-meta">
                    <span class="stream-tag">Threshold: {vehicle_thresh:.0%}</span>
                    <span class="stream-tag">10 Risk Features</span>
                    <span class="stream-tag">/predict/vehicle</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Launch Vehicle Workspace →", key="launch_vehicle", type="primary", use_container_width=True):
            st.session_state.selected_insurance_type = "Vehicle"
            st.rerun()

    with col_h:
        st.markdown(
            f"""
            <div class="stream-card">
                <div class="stream-icon-badge stream-icon-health">🏥</div>
                <h3 class="stream-title">Health Insurance Claims</h3>
                <p class="stream-desc">
                    Evaluates provider-level billing patterns using claim volumes, average claim amounts,
                    and unique patient concentration to surface anomalous reimbursement activity.
                </p>
                <div class="stream-meta">
                    <span class="stream-tag">Threshold: {health_thresh:.0%}</span>
                    <span class="stream-tag">3 Provider Metrics</span>
                    <span class="stream-tag">/predict/health</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Launch Health Workspace →", key="launch_health", type="primary", use_container_width=True):
            st.session_state.selected_insurance_type = "Health"
            st.rerun()

    st.stop()

# Sidebar navigation & workspace metadata
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">🛡️ FraudLens AI</div>
            <div class="sidebar-brand-sub">Claim Risk Scoring & Triage</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    insurance_type = st.selectbox(
        "Insurance Type",
        ["Vehicle", "Health"],
        index=0 if st.session_state.selected_insurance_type == "Vehicle" else 1,
    )
    if insurance_type != st.session_state.selected_insurance_type:
        st.session_state.selected_insurance_type = insurance_type
        st.session_state.sample_source_type = None

    config = MODEL_CONFIG[insurance_type]
    active_threshold = load_threshold(config["config_path"])
    active_endpoint = "/predict/vehicle" if insurance_type == "Vehicle" else "/predict/health"

    st.markdown(
        f"""
        <div class="sidebar-status-card">
            <div class="sidebar-status-row">
                <span class="sidebar-status-label">Active Stream</span>
                <span class="sidebar-status-val">{'🚗 Vehicle' if insurance_type == 'Vehicle' else '🏥 Health'}</span>
            </div>
            <div class="sidebar-status-row">
                <span class="sidebar-status-label">Risk Threshold</span>
                <span class="sidebar-status-val">{active_threshold:.0%}</span>
            </div>
            <div class="sidebar-status-row">
                <span class="sidebar-status-label">API Endpoint</span>
                <span class="sidebar-status-val">{active_endpoint}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_path = SAMPLE_DATA_PATHS[insurance_type]
    if sample_path.exists():
        if st.button(f"🧪 Load {insurance_type} Sample CSV", key="sidebar_load_sample"):
            st.session_state.sample_source_type = insurance_type

    with st.expander("📋 Required CSV Columns", expanded=False):
        for col_name in config["required_columns"]:
            st.markdown(f"- `{col_name}`")

    if st.button("← Switch Landing View", key="back_home"):
        st.session_state.selected_insurance_type = None
        st.session_state.sample_source_type = None
        st.rerun()

stream_icon = "🚗" if insurance_type == "Vehicle" else "🏥"
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-pill-row">
            <span class="hero-pill">{stream_icon} {insurance_type} Workspace</span>
            <span class="hero-pill">🎯 Decision Threshold: {active_threshold:.0%}</span>
            <span class="hero-pill">⚡ Live FastAPI + SHAP</span>
        </div>
        <h1 class="hero-title">{insurance_type} Insurance Fraud Detection</h1>
        <p class="hero-subtitle">
            Upload a claim batch CSV to compute real-time fraud probabilities, inspect flagged cases,
            and review SHAP feature explanations.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

for state_key in ["scored_df", "model", "threshold", "features", "id_column"]:
    if state_key not in st.session_state:
        st.session_state[state_key] = None

upload_col, action_col = st.columns([3.2, 1], vertical_alignment="center")
with upload_col:
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
with action_col:
    sample_path = SAMPLE_DATA_PATHS[insurance_type]
    if sample_path.exists():
        if st.button(f"🧪 Test {insurance_type} Sample", key="main_load_sample", type="primary", use_container_width=True):
            st.session_state.sample_source_type = insurance_type

data_source_frame: pd.DataFrame | None = None
active_source_label: str | None = None

if uploaded_file is not None:
    data_source_frame = load_uploaded_data(uploaded_file)
    active_source_label = uploaded_file.name
elif st.session_state.sample_source_type == insurance_type and SAMPLE_DATA_PATHS[insurance_type].exists():
    data_source_frame = pd.read_csv(SAMPLE_DATA_PATHS[insurance_type])
    active_source_label = SAMPLE_DATA_PATHS[insurance_type].name

if data_source_frame is not None:
    try:
        # Model is loaded locally only for SHAP explanations; scoring goes via API
        model = joblib.load(config["model_path"])
        threshold = active_threshold

        if insurance_type == "Vehicle":
            processed = prepare_vehicle_frame(data_source_frame)
            id_column = "PolicyNumber"
            api_endpoint = "/predict/vehicle"
        else:
            processed = prepare_health_frame(data_source_frame)
            id_column = "Provider"
            api_endpoint = "/predict/health"

        missing_columns = [column for column in config["required_columns"] if column not in processed.columns]
        if missing_columns:
            st.error(f"Missing required columns for {insurance_type.lower()} scoring: {missing_columns}")
        else:
            # Score every row by calling the FastAPI backend
            scored_df = score_via_api(
                processed,
                config["column_order"],
                api_endpoint,
                threshold,
            )

            # Report any API-level validation errors to the user
            failed_rows = scored_df[scored_df["api_error"] != ""]
            if not failed_rows.empty:
                st.warning(
                    f"{len(failed_rows)} row(s) could not be scored by the API and "
                    "were excluded from risk classification. See the 'api_error' column for details."
                )

            # Build integer-encoded feature matrix aligned to scored_df index for SHAP
            if insurance_type == "Vehicle":
                features = encode_vehicle_frame(processed)[config["column_order"]].apply(
                    pd.to_numeric, errors="coerce"
                ).fillna(0)
            else:
                features = processed[config["column_order"]].apply(
                    pd.to_numeric, errors="coerce"
                ).fillna(0)
            features = features.loc[scored_df.index]

            st.session_state.scored_df = scored_df
            st.session_state.model = model
            st.session_state.threshold = threshold
            st.session_state.features = features
            st.session_state.id_column = id_column

            valid_scored_df = scored_df[scored_df["prediction_status"] == "scored"]
            total_count = len(scored_df)
            high_risk_count = int((valid_scored_df["risk_score"] >= threshold).sum()) if not valid_scored_df.empty else 0
            genuine_count = int((valid_scored_df["risk_score"] < threshold).sum()) if not valid_scored_df.empty else 0
            avg_score_str = format_risk_percentage(valid_scored_df["risk_score"].mean()) if not valid_scored_df.empty else "N/A"
            high_pct = f"{(high_risk_count / len(valid_scored_df) * 100):.1f}% of scored" if len(valid_scored_df) else "0% scored"
            low_pct = f"{(genuine_count / len(valid_scored_df) * 100):.1f}% of scored" if len(valid_scored_df) else "0% scored"

            st.markdown('<div class="section-header">📊 Summary Metrics</div>', unsafe_allow_html=True)
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-accent" style="background: #2563EB;"></div>
                        <div class="kpi-label">Total Claims Uploaded</div>
                        <div class="kpi-value">{total_count}</div>
                        <div class="kpi-sub">Source: {html_lib.escape(str(active_source_label or 'CSV'))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-accent" style="background: #EF4444;"></div>
                        <div class="kpi-label">High Risk Count</div>
                        <div class="kpi-value" style="color: #DC2626;">{high_risk_count}</div>
                        <div class="kpi-sub">{high_pct} (≥ {threshold:.0%})</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k3:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-accent" style="background: #10B981;"></div>
                        <div class="kpi-label">Genuine Claims</div>
                        <div class="kpi-value" style="color: #059669;">{genuine_count}</div>
                        <div class="kpi-sub">{low_pct} (&lt; {threshold:.0%})</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k4:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-accent" style="background: #6366F1;"></div>
                        <div class="kpi-label">Average Risk Score</div>
                        <div class="kpi-value">{avg_score_str}</div>
                        <div class="kpi-sub">Across {len(valid_scored_df)} scored claim(s)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")

            # Visual Analytics Row
            if not valid_scored_df.empty:
                chart_col1, chart_col2 = st.columns(2, gap="medium")
                chart_df = valid_scored_df[[id_column, "ClaimantName", "risk_score"]].copy()
                chart_df["RiskPct"] = (chart_df["risk_score"] * 100).round(1)
                chart_df["Category"] = np.where(
                    chart_df["risk_score"] >= threshold, "High Risk", "Genuine"
                )
                chart_df["Label"] = chart_df[id_column].astype(str) + " · " + chart_df["ClaimantName"].astype(str)

                with chart_col1:
                    with st.container(border=True):
                        st.markdown("**📈 Risk Score Distribution**")
                        hist = (
                            alt.Chart(chart_df)
                            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                            .encode(
                                x=alt.X("RiskPct:Q", bin=alt.Bin(step=10, extent=[0, 100]), title="Risk Score (%)"),
                                y=alt.Y("count():Q", title="Number of Claims"),
                                color=alt.Color(
                                    "Category:N",
                                    scale=alt.Scale(domain=["High Risk", "Genuine"], range=["#EF4444", "#10B981"]),
                                    legend=alt.Legend(orient="top", title=None),
                                ),
                                tooltip=["count():Q", "Category:N"],
                            )
                            .properties(height=230)
                        )
                        threshold_rule = (
                            alt.Chart(pd.DataFrame({"thresh": [threshold * 100]}))
                            .mark_rule(color="#0F172A", strokeDash=[5, 4], strokeWidth=2)
                            .encode(x="thresh:Q")
                        )
                        st.altair_chart(hist + threshold_rule, use_container_width=True)

                with chart_col2:
                    with st.container(border=True):
                        st.markdown("**🔥 Top 10 Highest-Risk Claims**")
                        top_df = chart_df.sort_values("risk_score", ascending=False).head(10)
                        bar = (
                            alt.Chart(top_df)
                            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                            .encode(
                                x=alt.X("RiskPct:Q", scale=alt.Scale(domain=[0, 100]), title="Risk Score (%)"),
                                y=alt.Y("Label:N", sort="-x", title=None),
                                color=alt.Color(
                                    "Category:N",
                                    scale=alt.Scale(domain=["High Risk", "Genuine"], range=["#EF4444", "#10B981"]),
                                    legend=None,
                                ),
                                tooltip=[
                                    alt.Tooltip("Label:N", title="Claim"),
                                    alt.Tooltip("RiskPct:Q", title="Risk %"),
                                    alt.Tooltip("Category:N", title="Status"),
                                ],
                            )
                            .properties(height=230)
                        )
                        st.altair_chart(bar, use_container_width=True)

            # Filter & Queue Controls
            filter_col1, filter_col2 = st.columns([3, 1], vertical_alignment="bottom")
            with filter_col1:
                search_term = st.text_input(
                    "Search Claims",
                    placeholder=f"Filter by ClaimantName or {id_column}...",
                )

            filtered_df = scored_df.copy()
            if search_term:
                search_mask = (
                    filtered_df["ClaimantName"].astype(str).str.contains(search_term, case=False, na=False)
                    | filtered_df[id_column].astype(str).str.contains(search_term, case=False, na=False)
                )
                filtered_df = filtered_df[search_mask]

            with filter_col2:
                st.download_button(
                    label="⬇ Export Filtered CSV",
                    data=filtered_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{insurance_type.lower()}_scored_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            valid_filtered_df = filtered_df[filtered_df["prediction_status"] == "scored"]
            manual_df = valid_filtered_df[valid_filtered_df["risk_score"] >= threshold].copy()
            genuine_df = valid_filtered_df[valid_filtered_df["risk_score"] < threshold].copy()

            def style_risk_table(frame: pd.DataFrame, background_color: str, text_color: str = "#0F172A"):
                def row_style(_: pd.Series) -> list[str]:
                    return [f"background-color: {background_color}; color: {text_color};"] * len(frame.columns)

                return frame.style.apply(row_style, axis=1).format({"risk_score": "{:.1%}"})

            def ordered_columns(frame: pd.DataFrame) -> list[str]:
                if insurance_type == "Vehicle":
                    lead_columns = ["PolicyNumber", "ClaimantName", "risk_score"]
                else:
                    lead_columns = ["Provider", "ClaimantName", "risk_score"]
                return [*lead_columns, *[column for column in frame.columns if column not in set(lead_columns)]]

            tab_labels = [
                f"🚨 Manual Inspection Needed ({len(manual_df)})",
                f"✅ Genuine Claims ({len(genuine_df)})",
            ]
            if not failed_rows.empty:
                tab_labels.append(f"⚠️ Failed Rows ({len(failed_rows)})")

            tabs = st.tabs(tab_labels)
            with tabs[0]:
                st.caption(f"{len(manual_df)} claim(s) scored at or above the {threshold:.0%} threshold.")
                if manual_df.empty:
                    st.info("No manual inspection claims matched the current filters.")
                else:
                    manual_display = manual_df[ordered_columns(manual_df)]
                    st.dataframe(
                        style_risk_table(manual_display, "#FEF2F2", "#7F1D1D"),
                        use_container_width=True,
                        hide_index=True,
                    )

            with tabs[1]:
                st.caption(f"{len(genuine_df)} claim(s) scored below the {threshold:.0%} threshold.")
                if genuine_df.empty:
                    st.info("No genuine claims matched the current filters.")
                else:
                    genuine_display = genuine_df[ordered_columns(genuine_df)]
                    st.dataframe(
                        style_risk_table(genuine_display, "#ECFDF5", "#064E3B"),
                        use_container_width=True,
                        hide_index=True,
                    )

            if not failed_rows.empty:
                with tabs[2]:
                    st.caption(f"{len(failed_rows)} claim(s) failed API scoring.")
                    st.dataframe(failed_rows, use_container_width=True, hide_index=True)

            st.write("")
            with st.container(border=True):
                st.markdown('<div class="section-header">🔍 Detailed Risk Analysis (SHAP Explainability)</div>', unsafe_allow_html=True)
                available_ids = filtered_df[id_column].astype(str).unique().tolist()
                if not available_ids:
                    st.info("No rows available for detailed analysis.")
                else:
                    selected_id = st.selectbox(
                        f"Select {id_column}",
                        available_ids,
                        format_func=lambda value: display_name_for_id(filtered_df, id_column, value),
                    )

                    matching_rows = filtered_df[filtered_df[id_column].astype(str) == str(selected_id)]
                    detail_index = matching_rows.index[0]
                    detail_row = matching_rows.loc[detail_index]
                    detail_features = st.session_state.features.loc[[detail_index]]

                    left_col, right_col = st.columns([1.25, 1.75], gap="large")
                    with left_col:
                        percentage_value = format_risk_percentage(detail_row["risk_score"])
                        is_scored = detail_row["prediction_status"] == "scored" and not pd.isna(detail_row["risk_score"])
                        if is_scored:
                            label = risk_label(detail_row["risk_score"], threshold)
                            is_high = detail_row["risk_score"] >= threshold
                            gauge_class = "risk-gauge-high" if is_high else "risk-gauge-low"
                            fill_width = min(max(float(detail_row["risk_score"]) * 100.0, 2.0), 100.0)
                        else:
                            label = "Scoring Failed"
                            gauge_class = "risk-gauge-high"
                            fill_width = 0.0

                        st.markdown(
                            f"""
                            <div class="risk-gauge-card {gauge_class}">
                                <div style="font-size: 0.76rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; opacity: 0.9;">
                                    Fraud Risk Score
                                </div>
                                <div style="display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.5rem; margin-top: 0.35rem;">
                                    <span style="font-size: clamp(1.85rem, 2.4vw, 2.35rem); font-weight: 800; line-height: 1; white-space: nowrap;">{percentage_value}</span>
                                    <span style="background: rgba(255,255,255,0.22); padding: 0.28rem 0.72rem; border-radius: 999px; font-size: 0.82rem; font-weight: 700; white-space: nowrap; flex-shrink: 0;">
                                        {html_lib.escape(label)}
                                    </span>
                                </div>
                                <div class="risk-gauge-bar-track">
                                    <div class="risk-gauge-bar-fill" style="width: {fill_width:.1f}%;"></div>
                                </div>
                                <div style="font-size: 0.78rem; opacity: 0.9; margin-top: 0.55rem;">
                                    Decision threshold: {threshold:.0%}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.write("")
                        st.markdown(
                            f"""
                            <div class="claimant-card">
                                <div class="claimant-meta-label">Claimant Name</div>
                                <div class="claimant-meta-value">{html_lib.escape(str(detail_row['ClaimantName']))}</div>
                                <div class="claimant-meta-label">{html_lib.escape(id_column)}</div>
                                <div class="claimant-meta-value" style="font-family: 'JetBrains Mono', monospace;">{html_lib.escape(str(selected_id))}</div>
                                <div class="claimant-meta-label">Prediction Status</div>
                                <div class="claimant-meta-value" style="margin-bottom: 0;">{html_lib.escape(str(detail_row['prediction_status']).title())}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    with right_col:
                        st.markdown("**Top 3 Contributing Factors**")
                        try:
                            explainer = shap.TreeExplainer(st.session_state.model)
                            raw_shap_values = explainer.shap_values(detail_features)
                            shap_array = positive_class_shap_values(
                                raw_shap_values,
                                detail_features.shape[1],
                            )
                            factor_items = shap_factor_details(detail_features, shap_array, insurance_type)
                            for item in factor_items:
                                card_cls = "shap-card-up" if item["is_increasing"] else "shap-card-down"
                                badge_cls = "shap-badge-up" if item["is_increasing"] else "shap-badge-down"
                                badge_txt = "▲ Increases Risk" if item["is_increasing"] else "▼ Decreases Risk"
                                st.markdown(
                                    f"""
                                    <div class="shap-card {card_cls}">
                                        <div class="shap-card-header">
                                            <span class="shap-feature-name">{html_lib.escape(str(item['feature']))}</span>
                                            <span class="shap-badge {badge_cls}">{badge_txt}</span>
                                        </div>
                                        <p class="shap-text">{html_lib.escape(str(item['sentence']))}</p>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                        except Exception as exc:
                            st.info(f"Could not generate plain-language explanations: {exc}")
    except Exception as exc:
        st.error(f"Unable to score the uploaded file: {exc}")
else:
    st.markdown(
        f"""
        <div class="claimant-card" style="background: #FFFFFF; text-align: center; padding: 2.25rem 1.5rem; margin-top: 0.5rem;">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">📂</div>
            <div style="font-size: 1.08rem; font-weight: 700; color: #0F172A;">Ready to Score {insurance_type} Claims</div>
            <p style="font-size: 0.9rem; color: #64748B; max-width: 520px; margin: 0.35rem auto 0 auto;">
                Drag and drop a CSV file above, or click <strong>Test {insurance_type} Sample</strong> to run an instant demonstration with {len(config['required_columns'])} required columns.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

