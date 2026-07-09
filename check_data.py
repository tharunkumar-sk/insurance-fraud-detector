from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"


def describe_csv(file_name: str) -> None:
    file_path = DATA_DIR / file_name
    data_frame = pd.read_csv(file_path)

    print(f"{file_name}")
    print(f"Shape: {data_frame.shape}")
    print("First 5 rows:")
    print(data_frame.head())
    print("Columns:")
    print(list(data_frame.columns))
    print()


def main() -> None:
    describe_csv("fraud_oracle.csv")
    describe_csv("Train-1542865627584.csv")


if __name__ == "__main__":
    main()