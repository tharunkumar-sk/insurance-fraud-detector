from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data" / "health"


def main() -> None:
    train_df = pd.read_csv(DATA_DIR / "Train-1542865627584.csv")
    outpatient_df = pd.read_csv(DATA_DIR / "Train_Outpatientdata-1542865627584.csv")

    merged_df = pd.merge(train_df, outpatient_df, on="Provider")

    print(f"Merged shape: {merged_df.shape}")
    print("First 5 rows:")
    print(merged_df.head())


if __name__ == "__main__":
    main()