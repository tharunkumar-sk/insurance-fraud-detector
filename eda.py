from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


DATA_PATH = Path(__file__).resolve().parent / "data" / "vehicle" / "fraud_oracle.csv"


def main() -> None:
	data_frame = pd.read_csv(DATA_PATH)
	fraud_labels = data_frame["FraudFound_P"].map({0: "Non-Fraud", 1: "Fraud"})

	print("FraudFound_P value counts:")
	print(data_frame["FraudFound_P"].value_counts())

	print("\nPastNumberOfClaims describe():")
	print(data_frame["PastNumberOfClaims"].describe())

	print("\nDays_Policy_Claim describe():")
	print(data_frame["Days_Policy_Claim"].describe())

	print("\nVehiclePrice describe():")
	print(data_frame["VehiclePrice"].describe())

	plt.figure(figsize=(6, 4))
	sns.countplot(x=fraud_labels, hue=fraud_labels, palette="Set2", legend=False)
	plt.title("Fraud vs Non-Fraud")
	plt.xlabel("Fraud Status")
	plt.ylabel("Count")
	plt.tight_layout()
	plt.show()


if __name__ == "__main__":
	main()
