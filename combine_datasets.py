from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"


def main() -> None:
    vehicle_df = pd.read_csv(DATA_DIR / "vehicle" / "vehicle_features.csv")
    health_df = pd.read_csv(DATA_DIR / "health" / "health_features.csv")

    combined_df = pd.concat([vehicle_df, health_df], ignore_index=True, sort=False)

    print(f"Shape: {combined_df.shape}")
    print("Columns:")
    print(list(combined_df.columns))
    print("Policy type counts:")
    print(combined_df["policy_type"].value_counts())

    output_path = DATA_DIR / "combined_claims.csv"
    combined_df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()