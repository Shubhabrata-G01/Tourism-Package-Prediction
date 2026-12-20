import pandas as pd
import os
from sklearn.model_selection import train_test_split

# 1. Load data
df = pd.read_csv("tourism_project/data/tourism.csv")

# 2. Drop unique index or identifier columns
columns_to_drop = ["Unnamed: 0", "CustomerID"]
existing_to_drop = [col for col in columns_to_drop if col in df.columns]
df = df.drop(columns=existing_to_drop)

# 3. Handle identical duplicate records to prevent train-test contamination
dup_count = df.duplicated().sum()
if dup_count > 0:
    print(f"Found and removed {dup_count} duplicate rows.")
    df = df.drop_duplicates().reset_index(drop=True)

# 4. Standardize text strings in Gender column
if 'Gender' in df.columns:
    df['Gender'] = df['Gender'].replace('Fe Male', 'Female')

# 5. Separate features and target
X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# 6. Stratified Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 7. Write to local CSV files
X_train.to_csv("Xtrain.csv", index=False)
X_test.to_csv("Xtest.csv", index=False)
y_train.to_csv("ytrain.csv", index=False)
y_test.to_csv("ytest.csv", index=False)

print("Data split successfully completed with duplicate removal.")
