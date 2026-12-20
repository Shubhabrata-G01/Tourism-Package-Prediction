import pandas as pd
import os

data_path = "tourism_project/data/tourism.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Dataset not found at {data_path}.")

df = pd.read_csv(data_path)
expected_columns = ["CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
                    "Occupation", "Gender", "NumberOfPersonVisiting", "PreferredPropertyStar",
                    "MaritalStatus", "NumberOfTrips", "Passport", "OwnCar",
                    "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
                    "PitchSatisfactionScore", "ProductPitched", "NumberOfFollowups",
                    "DurationOfPitch"]

missing = [c for c in expected_columns if c not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing expected columns: {missing}")

print("=== Dataset Summary (Data Registration Step) ===")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("\n--- Missing Values ---")
print(df.isnull().sum())
print("\n--- Column Types ---")
print(df.dtypes)
print("\n--- Target Purchase Distribution (ProdTaken) ---")
p_count = df['ProdTaken'].value_counts(normalize=True)
for k, v in p_count.items():
    print(f"  Value {k}: {v*100:.2f}%")
