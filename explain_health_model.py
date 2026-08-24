from pathlib import Path

import matplotlib.pyplot as plt
import joblib
import pandas as pd
import shap
from sklearn.model_selection import train_test_split


DATA_PATH = Path(__file__).resolve().parent / "data" / "health" / "health_features.csv"
MODEL_PATH = Path(__file__).resolve().parent / "health_fraud_model.pkl"
PLOT_PATH = Path(__file__).resolve().parent / "health_shap_summary.png"
FEATURE_COLUMNS = ["total_claims_count", "average_claim_amount", "unique_patients_count"]


def main() -> None:
    model = joblib.load(MODEL_PATH)
    data_frame = pd.read_csv(DATA_PATH)

    if not pd.api.types.is_numeric_dtype(data_frame["fraud_label"]):
        data_frame["fraud_label"] = data_frame["fraud_label"].astype(str).str.strip().str.lower().map({"no": 0, "yes": 1})

    data_frame["fraud_label"] = pd.to_numeric(data_frame["fraud_label"], errors="coerce").fillna(0).astype(int)

    features = data_frame[FEATURE_COLUMNS]
    target = data_frame["fraud_label"]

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