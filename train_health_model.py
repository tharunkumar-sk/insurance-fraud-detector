from pathlib import Path
import json

import pandas as pd
import joblib
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


DATA_PATH = Path(__file__).resolve().parent / "data" / "health" / "health_features.csv"
FEATURE_COLUMNS = ["total_claims_count", "average_claim_amount", "unique_patients_count"]
MODEL_PATH = Path(__file__).resolve().parent / "health_fraud_model.pkl"
CONFIG_PATH = Path(__file__).resolve().parent / "health_model_config.json"
CHOSEN_THRESHOLD = 0.3


def main() -> None:
    data_frame = pd.read_csv(DATA_PATH)

    if not pd.api.types.is_numeric_dtype(data_frame["fraud_label"]):
        data_frame["fraud_label"] = data_frame["fraud_label"].astype(str).str.strip().str.lower().map({"no": 0, "yes": 1})

    data_frame["fraud_label"] = pd.to_numeric(data_frame["fraud_label"], errors="coerce").fillna(0).astype(int)

    features = data_frame[FEATURE_COLUMNS]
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