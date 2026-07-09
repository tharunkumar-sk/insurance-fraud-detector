from pathlib import Path

import pandas as pd


DATA_PATH = Path(__file__).resolve().parent / "data" / "combined_claims.csv"

VEHICLE_PRICE_MAP = {
    "less than 20000": 0,
    "20000 to 29000": 1,
    "30000 to 39000": 2,
    "40000 to 59000": 3,
    "60000 to 69000": 4,
    "more than 69000": 5,
}


def encode_binary(series: pd.Series) -> pd.Series:
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.map({"no": 0, "yes": 1, "0": 0, "1": 1, "false": 0, "true": 1})


def main() -> None:
    data_frame = pd.read_csv(DATA_PATH)

    data_frame["policy_type"] = data_frame["policy_type"].map({"vehicle": 0, "health": 1})

    # Convert VehiclePrice from bucketed text categories (like '20000 to 29000', 'less than 20000') into ordered numeric codes, similar to how PastNumberOfClaims was converted earlier.
    data_frame["VehiclePrice"] = data_frame["VehiclePrice"].map(VEHICLE_PRICE_MAP)

    for column in ["PoliceReportFiled", "WitnessPresent"]:
        if pd.api.types.is_numeric_dtype(data_frame[column]):
            data_frame[column] = data_frame[column].fillna(0).astype(int)
        else:
            data_frame[column] = encode_binary(data_frame[column]).fillna(0).astype(int)

    numeric_columns = data_frame.select_dtypes(include="number").columns
    data_frame[numeric_columns] = data_frame[numeric_columns].fillna(0)

    data_frame = data_frame.fillna(0)

    print(f"Shape: {data_frame.shape}")
    print("Remaining NaN values by column:")
    print(data_frame.isnull().sum())

    output_path = Path(__file__).resolve().parent / "data" / "model_ready_data.csv"
    data_frame.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()