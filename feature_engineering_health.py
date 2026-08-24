from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data" / "health"


def main() -> None:
    train_df = pd.read_csv(DATA_DIR / "Train-1542865627584.csv")
    outpatient_df = pd.read_csv(DATA_DIR / "Train_Outpatientdata-1542865627584.csv")

    merged_df = outpatient_df.merge(train_df, on="Provider", how="left")

    features_df = (
        merged_df.groupby("Provider", as_index=False)
        .agg(
            total_claims_count=("ClaimID", "count"),
            average_claim_amount=("InscClaimAmtReimbursed", "mean"),
            unique_patients_count=("BeneID", "nunique"),
            PotentialFraud=("PotentialFraud", "first"),
        )
        .rename(columns={"PotentialFraud": "fraud_label"})
    )

    features_df["fraud_label"] = features_df["fraud_label"].map({"No": 0, "Yes": 1})
    features_df["policy_type"] = "health"

    final_df = features_df[
        [
            "policy_type",
            "total_claims_count",
            "average_claim_amount",
            "unique_patients_count",
            "fraud_label",
        ]
    ]

    output_path = DATA_DIR / "health_features.csv"
    final_df.to_csv(output_path, index=False)

    print(final_df.head())
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()