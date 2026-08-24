from pathlib import Path
import json

import pandas as pd
import joblib
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


DATA_PATH = Path(__file__).resolve().parent / "data" / "vehicle" / "vehicle_features.csv"
SOURCE_PATH = Path(__file__).resolve().parent / "data" / "vehicle" / "fraud_oracle.csv"
MODEL_PATH = Path(__file__).resolve().parent / "vehicle_fraud_model.pkl"
CONFIG_PATH = Path(__file__).resolve().parent / "vehicle_model_config.json"
SAMPLE_PATH = Path(__file__).resolve().parent / "testing" / "vehicle_test_sample.csv"
CHOSEN_THRESHOLD = 0.2
IDENTIFIER_COLUMNS = ["PolicyNumber"]
FEATURE_COLUMNS = [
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


def main() -> None:
    data_frame = pd.read_csv(DATA_PATH)
    source_frame = pd.read_csv(
        SOURCE_PATH,
        usecols=["Age", "Sex", "MaritalStatus", "Fault", "AddressChange_Claim"],
    )

    data_frame = pd.concat([data_frame.reset_index(drop=True), source_frame.reset_index(drop=True)], axis=1)

    data_frame["policy_type"] = data_frame["policy_type"].map({"vehicle": 0, "health": 1}).fillna(0)

    for column, mapping in [
        ("PastNumberOfClaims", PAST_NUMBER_OF_CLAIMS_MAP),
        ("Days_Policy_Claim", Days_Policy_Claim_MAP),
        ("AgeOfVehicle", AGE_OF_VEHICLE_MAP),
        ("VehiclePrice", VEHICLE_PRICE_MAP),
    ]:
        if pd.api.types.is_numeric_dtype(data_frame[column]):
            data_frame[column] = pd.to_numeric(data_frame[column], errors="coerce")
        else:
            data_frame[column] = data_frame[column].map(mapping)

    for column in ["PoliceReportFiled", "WitnessPresent"]:
        if pd.api.types.is_numeric_dtype(data_frame[column]):
            data_frame[column] = data_frame[column].fillna(0).astype(int)
        else:
            data_frame[column] = encode_binary(data_frame[column]).fillna(0).astype(int)

    data_frame["Age"] = pd.to_numeric(data_frame["Age"], errors="coerce").fillna(0)
    data_frame["Sex"] = data_frame["Sex"].astype(str).str.strip().str.lower().map(SEX_MAP).fillna(0).astype(int)
    data_frame["MaritalStatus"] = (
        data_frame["MaritalStatus"].astype(str).str.strip().str.lower().map(MARITAL_STATUS_MAP).fillna(0).astype(int)
    )
    data_frame["Fault"] = data_frame["Fault"].astype(str).str.strip().str.lower().map(FAULT_MAP).fillna(0).astype(int)
    data_frame["AddressChange_Claim"] = (
        data_frame["AddressChange_Claim"].astype(str).str.strip().str.lower().map(ADDRESS_CHANGE_MAP).fillna(0).astype(int)
    )

    data_frame = data_frame.fillna(0)

    sample_columns = ["PolicyNumber", *FEATURE_COLUMNS, "fraud_label"]
    data_frame[sample_columns].head(20).to_csv(SAMPLE_PATH, index=False)
    print(f"Saved sample: {SAMPLE_PATH}")

    features = data_frame[FEATURE_COLUMNS].copy()
    target = data_frame["fraud_label"]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    print("Training class distribution before SMOTE:")
    print(y_train.value_counts())

    smote = SMOTE(random_state=42)
    x_train_resampled, y_train_resampled = smote.fit_resample(x_train, y_train)

    print("\nTraining class distribution after SMOTE:")
    print(pd.Series(y_train_resampled).value_counts())

    model = XGBClassifier(random_state=42, eval_metric="logloss")
    model.fit(x_train_resampled, y_train_resampled)

    y_pred = model.predict(x_test)

    print("\nModel evaluation on test set:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"F1-score: {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    y_proba = model.predict_proba(x_test)[:, 1]
    print("\nThreshold sweep:")
    for threshold in [i / 10 for i in range(1, 10)]:
        threshold_pred = (y_proba >= threshold).astype(int)
        print(
            f"Threshold: {threshold:.1f} | "
            f"Precision: {precision_score(y_test, threshold_pred, zero_division=0):.4f} | "
            f"Recall: {recall_score(y_test, threshold_pred, zero_division=0):.4f} | "
            f"F1-score: {f1_score(y_test, threshold_pred, zero_division=0):.4f}"
        )

    joblib.dump(model, MODEL_PATH)
    with open(CONFIG_PATH, "w", encoding="utf-8") as config_file:
        json.dump({"threshold": CHOSEN_THRESHOLD}, config_file, indent=2)

    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved config: {CONFIG_PATH}")


if __name__ == "__main__":
    main()