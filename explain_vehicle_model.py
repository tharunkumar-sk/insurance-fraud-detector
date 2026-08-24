from pathlib import Path

import matplotlib.pyplot as plt
import joblib
import pandas as pd
import shap
from sklearn.model_selection import train_test_split


DATA_PATH = Path(__file__).resolve().parent / "data" / "vehicle" / "vehicle_features.csv"
SOURCE_PATH = Path(__file__).resolve().parent / "data" / "vehicle" / "fraud_oracle.csv"
MODEL_PATH = Path(__file__).resolve().parent / "vehicle_fraud_model.pkl"
PLOT_PATH = Path(__file__).resolve().parent / "vehicle_shap_summary.png"
IDENTIFIER_COLUMNS = ["PolicyNumber"]

PAST_NUMBER_OF_CLAIMS_MAP = {
    "none": 0,
    "1": 1,
    "2 to 4": 2,
    "more than 4": 3,
}

Days_Policy_Claim_MAP = {
    "none": 0,
    "8 to 15": 1,
    "15 to 30": 2,
    "more than 30": 3,
}

AGE_OF_VEHICLE_MAP = {
    "new": 0,
    "2 years": 1,
    "3 years": 2,
    "4 years": 3,
    "5 years": 4,
    "6 years": 5,
    "7 years": 6,
    "more than 7": 7,
}

VEHICLE_PRICE_MAP = {
    "less than 20000": 0,
    "20000 to 29000": 1,
    "30000 to 39000": 2,
    "40000 to 59000": 3,
    "60000 to 69000": 4,
    "more than 69000": 5,
}

SEX_MAP = {"female": 0, "male": 1}
MARITAL_STATUS_MAP = {"single": 0, "married": 1, "widow": 2, "divorced": 3}
FAULT_MAP = {"policy holder": 0, "third party": 1}
ADDRESS_CHANGE_MAP = {
    "no change": 0,
    "under 6 months": 1,
    "1 year": 2,
    "2 to 3 years": 3,
    "4 to 8 years": 4,
    "more than 8 years": 5,
}


def encode_binary(series: pd.Series) -> pd.Series:
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.map({"no": 0, "yes": 1, "0": 0, "1": 1, "false": 0, "true": 1})


def build_feature_frame() -> pd.DataFrame:
    vehicle_df = pd.read_csv(DATA_PATH)
    source_df = pd.read_csv(
        SOURCE_PATH,
        usecols=["Age", "Sex", "MaritalStatus", "Fault", "AddressChange_Claim"],
    )

    feature_frame = pd.concat([vehicle_df.reset_index(drop=True), source_df.reset_index(drop=True)], axis=1)

    feature_frame["policy_type"] = feature_frame["policy_type"].map({"vehicle": 0, "health": 1}).fillna(0)

    for column, mapping in [
        ("PastNumberOfClaims", PAST_NUMBER_OF_CLAIMS_MAP),
        ("Days_Policy_Claim", Days_Policy_Claim_MAP),
        ("AgeOfVehicle", AGE_OF_VEHICLE_MAP),
        ("VehiclePrice", VEHICLE_PRICE_MAP),
    ]:
        if pd.api.types.is_numeric_dtype(feature_frame[column]):
            feature_frame[column] = pd.to_numeric(feature_frame[column], errors="coerce")
        else:
            feature_frame[column] = feature_frame[column].map(mapping)

    for column in ["PoliceReportFiled", "WitnessPresent"]:
        if pd.api.types.is_numeric_dtype(feature_frame[column]):
            feature_frame[column] = feature_frame[column].fillna(0).astype(int)
        else:
            feature_frame[column] = encode_binary(feature_frame[column]).fillna(0).astype(int)

    feature_frame["Age"] = pd.to_numeric(feature_frame["Age"], errors="coerce").fillna(0)
    feature_frame["Sex"] = feature_frame["Sex"].astype(str).str.strip().str.lower().map(SEX_MAP).fillna(0).astype(int)
    feature_frame["MaritalStatus"] = (
        feature_frame["MaritalStatus"].astype(str).str.strip().str.lower().map(MARITAL_STATUS_MAP).fillna(0).astype(int)
    )
    feature_frame["Fault"] = feature_frame["Fault"].astype(str).str.strip().str.lower().map(FAULT_MAP).fillna(0).astype(int)
    feature_frame["AddressChange_Claim"] = (
        feature_frame["AddressChange_Claim"].astype(str).str.strip().str.lower().map(ADDRESS_CHANGE_MAP).fillna(0).astype(int)
    )

    return feature_frame.fillna(0)


def main() -> None:
    model = joblib.load(MODEL_PATH)
    feature_frame = build_feature_frame()

    features = feature_frame.drop(columns=["fraud_label", *IDENTIFIER_COLUMNS], errors="ignore")
    target = feature_frame["fraud_label"]

    _, x_test, _, _ = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_test)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    shap.summary_plot(shap_values, x_test, show=False)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP summary plot: {PLOT_PATH}")


if __name__ == "__main__":
    main()