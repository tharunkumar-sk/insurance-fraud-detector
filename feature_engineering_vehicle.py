from pathlib import Path

import pandas as pd


DATA_PATH = Path(__file__).resolve().parent / "data" / "vehicle" / "fraud_oracle.csv"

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


def main() -> None:
    data_frame = pd.read_csv(DATA_PATH)

    converted_df = data_frame.copy()
    converted_df["policy_type"] = "vehicle"
    converted_df["PastNumberOfClaims"] = converted_df["PastNumberOfClaims"].map(PAST_NUMBER_OF_CLAIMS_MAP)
    converted_df["Days_Policy_Claim"] = converted_df["Days_Policy_Claim"].map(Days_Policy_Claim_MAP)
    converted_df["AgeOfVehicle"] = converted_df["AgeOfVehicle"].map(AGE_OF_VEHICLE_MAP)

    final_df = converted_df[
        [
            "PolicyNumber",
            "policy_type",
            "PastNumberOfClaims",
            "Days_Policy_Claim",
            "AgeOfVehicle",
            "DriverRating",
            "PoliceReportFiled",
            "WitnessPresent",
            "VehiclePrice",
            "FraudFound_P",
        ]
    ].rename(columns={"FraudFound_P": "fraud_label"})

    output_path = Path(__file__).resolve().parent / "data" / "vehicle" / "vehicle_features.csv"
    final_df.to_csv(output_path, index=False)

    print(final_df.head())
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()