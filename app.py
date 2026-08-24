from pathlib import Path
import json

import joblib
import requests
import pandas as pd
import streamlit as st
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

    Rows that fail validation or encounter network errors get risk_score=0.0
    and an 'api_error' column with the error message so the user can inspect.
    """
    scores: list[float] = []
    errors: list[str] = []
    url = f"{API_BASE_URL}{endpoint}"

    progress = st.progress(0, text="Scoring rows via API…")
    total = len(processed)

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
                detail = response.json().get("detail", response.text)
                scores.append(0.0)
                errors.append(str(detail))
        except requests.RequestException as exc:
            scores.append(0.0)
            errors.append(str(exc))
        progress.progress((i + 1) / total, text=f"Scoring row {i + 1} / {total}…")

    progress.empty()

    scored = processed.copy()
    scored["risk_score"] = scores
    scored["api_error"] = errors
    scored["predicted_fraud"] = (scored["risk_score"] >= threshold).astype(int)
    return scored.sort_values("risk_score", ascending=False)





def format_risk_percentage(value: float) -> str:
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


def shap_sentences(
    row_features: pd.DataFrame,
    shap_values: np.ndarray,
    insurance_type: str,
    top_n: int = 3,
) -> list[str]:
    row = row_features.iloc[0]
    top_indices = np.argsort(np.abs(shap_values))[::-1][:top_n]
    sentences: list[str] = []

    for index in top_indices:
        feature_name = row_features.columns[index]
        sentences.append(explain_feature(feature_name, row[feature_name], shap_values[index], insurance_type))

    return sentences


st.set_page_config(page_title="Fraud Detection Platform", layout="wide")

st.markdown(
    """
    <style>
    @keyframes fadeIn {
        from {
            opacity: 0;
            transform: translateY(12px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes pulseIcon {
        0%, 100% {
            transform: translateY(0) scale(1);
        }
        50% {
            transform: translateY(-4px) scale(1.08);
        }
    }

    [data-testid="stRadio"] [role="radiogroup"] > label {
        border: 1px solid rgba(49, 51, 63, 0.16);
        border-radius: 1rem;
        padding: 1rem 1.2rem;
        margin: 0.35rem 0;
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.98) 0%, rgba(245, 247, 250, 0.96) 100%);
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.06);
        transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
        animation: fadeIn 0.65s ease both;
    }

    [data-testid="stRadio"] [role="radiogroup"] > label:nth-of-type(1) {
        animation-delay: 0.08s;
    }

    [data-testid="stRadio"] [role="radiogroup"] > label:nth-of-type(2) {
        animation-delay: 0.22s;
    }

    [data-testid="stRadio"] [role="radiogroup"] > label:hover {
        transform: scale(1.03);
        box-shadow: 0 16px 32px rgba(15, 23, 42, 0.1);
        border-color: rgba(255, 75, 75, 0.35);
    }

    [data-testid="stRadio"] [role="radiogroup"] > label:nth-of-type(1)::before,
    [data-testid="stRadio"] [role="radiogroup"] > label:nth-of-type(2)::before {
        display: inline-block;
        margin-right: 0.65rem;
        font-size: 1.8rem;
        line-height: 1;
        animation: pulseIcon 1.9s ease-in-out infinite;
    }

    [data-testid="stRadio"] [role="radiogroup"] > label:nth-of-type(1)::before {
        content: "🚗";
    }

    [data-testid="stRadio"] [role="radiogroup"] > label:nth-of-type(2)::before {
        content: "🏥";
        animation-delay: 0.22s;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "selected_insurance_type" not in st.session_state:
    st.session_state.selected_insurance_type = None

if st.session_state.selected_insurance_type is None:
    landing = st.container(border=True)
    with landing:
        st.markdown("## Select Insurance Type: Vehicle or Health")
        st.write("Choose a claim stream to load the fraud dashboard.")
        selected_insurance = st.radio(
            "Select Insurance Type",
            ["Vehicle", "Health"],
            index=None,
            horizontal=True,
            label_visibility="collapsed",
        )
        if selected_insurance is not None:
            st.session_state.selected_insurance_type = selected_insurance
            st.rerun()
    st.stop()

insurance_type = st.sidebar.selectbox(
    "Insurance Type",
    ["Vehicle", "Health"],
    index=0 if st.session_state.selected_insurance_type == "Vehicle" else 1,
)
st.session_state.selected_insurance_type = insurance_type
config = MODEL_CONFIG[insurance_type]

st.title("🔍 Fraud Detection Platform")
st.markdown("### Intelligent Risk Scoring for Insurance Claims")
st.divider()

if "scored_df" not in st.session_state:
    st.session_state.scored_df = None
if "model" not in st.session_state:
    st.session_state.model = None
if "threshold" not in st.session_state:
    st.session_state.threshold = None
if "features" not in st.session_state:
    st.session_state.features = None
if "id_column" not in st.session_state:
    st.session_state.id_column = None

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        # Model is loaded locally only for SHAP explanations; scoring goes via API
        model = joblib.load(config["model_path"])
        threshold = load_threshold(config["config_path"])
        data_frame = load_uploaded_data(uploaded_file)

        if insurance_type == "Vehicle":
            processed = prepare_vehicle_frame(data_frame)
            id_column = "PolicyNumber"
            api_endpoint = "/predict/vehicle"
        else:
            processed = prepare_health_frame(data_frame)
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
                    "were given a risk score of 0. See the 'api_error' column for details."
                )

            # Build integer-encoded feature matrix for SHAP (local explainer)
            if insurance_type == "Vehicle":
                features = encode_vehicle_frame(processed)[config["column_order"]].apply(
                    pd.to_numeric, errors="coerce"
                ).fillna(0)
            else:
                features = processed[config["column_order"]].apply(
                    pd.to_numeric, errors="coerce"
                ).fillna(0)

            st.session_state.scored_df = scored_df
            st.session_state.model = model
            st.session_state.threshold = threshold
            st.session_state.features = features
            st.session_state.id_column = id_column

            summary_container = st.container(border=True)
            with summary_container:
                st.subheader("📊 Summary Metrics")
                metric_col1, metric_col2, metric_col3 = st.columns(3)
                with metric_col1:
                    st.metric("Total Claims Uploaded", len(scored_df))
                with metric_col2:
                    st.metric("High Risk Count", int((scored_df["risk_score"] >= threshold).sum()))
                with metric_col3:
                    st.metric("Average Risk Score", format_risk_percentage(scored_df["risk_score"].mean()))

            search_term = st.text_input("Search by ClaimantName or ID", placeholder="Enter name or ID...")

            filtered_df = scored_df.copy()
            if search_term:
                search_mask = (
                    filtered_df["ClaimantName"].astype(str).str.contains(search_term, case=False, na=False)
                    | filtered_df[id_column].astype(str).str.contains(search_term, case=False, na=False)
                )
                filtered_df = filtered_df[search_mask]

            manual_df = filtered_df[filtered_df["risk_score"] >= threshold].copy()
            genuine_df = filtered_df[filtered_df["risk_score"] < threshold].copy()

            def build_display_frame(frame: pd.DataFrame) -> pd.DataFrame:
                display_frame = frame.copy()
                display_frame["risk_score"] = display_frame["risk_score"].apply(lambda value: round(value * 100, 1))
                return display_frame

            def style_risk_table(frame: pd.DataFrame, background_color: str):
                def row_style(_: pd.Series) -> list[str]:
                    return [f"background-color: {background_color};"] * len(frame.columns)

                return frame.style.apply(row_style, axis=1).format({"risk_score": "{:.1f}%"})

            def ordered_columns(frame: pd.DataFrame) -> list[str]:
                if insurance_type == "Vehicle":
                    lead_columns = ["PolicyNumber", "ClaimantName", "risk_score"]
                else:
                    lead_columns = ["Provider", "ClaimantName", "risk_score"]
                return [*lead_columns, *[column for column in frame.columns if column not in set(lead_columns)]]

            table_container = st.container(border=True)
            with table_container:
                st.subheader("📋 Manual Inspection Needed")
                st.write(f"{len(manual_df)} claim(s) above the risk threshold.")
                if manual_df.empty:
                    st.info("No manual inspection claims matched the current filters.")
                else:
                    manual_display = build_display_frame(manual_df)[ordered_columns(manual_df)]
                    st.dataframe(
                        style_risk_table(manual_display, "#fdecea"),
                        use_container_width=True,
                        hide_index=True,
                    )

            genuine_container = st.container(border=True)
            with genuine_container:
                st.subheader("📋 Genuine Claims")
                st.write(f"{len(genuine_df)} claim(s) below the risk threshold.")
                if genuine_df.empty:
                    st.info("No genuine claims matched the current filters.")
                else:
                    genuine_display = build_display_frame(genuine_df)[ordered_columns(genuine_df)]
                    st.dataframe(
                        style_risk_table(genuine_display, "#e8f5e9"),
                        use_container_width=True,
                        hide_index=True,
                    )

            st.download_button(
                label="Download filtered results as CSV",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{insurance_type.lower()}_scored_results.csv",
                mime="text/csv",
            )

            detail_container = st.container(border=True)
            with detail_container:
                st.subheader("🔍 Detailed Risk Analysis")
                available_ids = filtered_df[id_column].astype(str).unique().tolist()
                if not available_ids:
                    st.info("No rows available for detailed analysis.")
                else:
                    selected_id = st.selectbox(
                        f"Select {id_column}",
                        available_ids,
                        format_func=lambda value: display_name_for_id(filtered_df, id_column, value),
                    )

                    detail_row = filtered_df[filtered_df[id_column].astype(str) == str(selected_id)].iloc[0]
                    detail_features = st.session_state.features[
                        filtered_df[id_column].astype(str) == str(selected_id)
                    ].iloc[0:1]

                    detail_col1, detail_col2 = st.columns([1, 1.6])
                    with detail_col1:
                        st.markdown("**Claimant Name**")
                        st.write(detail_row["ClaimantName"])
                        st.markdown("**ID**")
                        st.write(str(selected_id))
                    with detail_col2:
                        percentage_value = format_risk_percentage(detail_row["risk_score"])
                        label = risk_label(detail_row["risk_score"], threshold)
                        color = risk_color(detail_row["risk_score"], threshold)
                        st.markdown(
                            f"<div style='padding: 1rem 1.25rem; border-radius: 0.85rem; background: {color}; color: white;'>"
                            f"<div style='font-size: 0.95rem; opacity: 0.9;'>Risk Percentage</div>"
                            f"<div style='font-size: 2.4rem; font-weight: 700; line-height: 1.1;'>{percentage_value}</div>"
                            f"<div style='font-size: 1rem; margin-top: 0.35rem;'>{label}</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

                    try:
                        explainer = shap.TreeExplainer(st.session_state.model)
                        raw_shap_values = explainer.shap_values(detail_features)
                        if isinstance(raw_shap_values, list):
                            shap_array = raw_shap_values[1][0]
                        else:
                            shap_array = np.asarray(raw_shap_values)[0]

                        sentences = shap_sentences(detail_features, shap_array, insurance_type)
                        st.markdown("**Top 3 contributing factors**")
                        for sentence in sentences:
                            st.write(f"- {sentence}")
                    except Exception as exc:
                        st.info(f"Could not generate plain-language explanations: {exc}")
    except Exception as exc:
        st.error(f"Unable to score the uploaded file: {exc}")
else:
    st.info("Choose an insurance type and upload a CSV to generate risk scores.")