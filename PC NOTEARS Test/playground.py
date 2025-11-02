# downlaod the sach data

# Install bnlearn
# pip install bnlearn

import bnlearn as bn
import pandas as pd

# Load Sachs dataset from bnlearn
print("Loading Sachs dataset from bnlearn library...")
df = bn.import_example('sachs')

print("\nDataset Info:")
print(f"Shape: {df.shape}")
print(f"\nColumns: {list(df.columns)}")
print(f"\nFirst few rows:")
print(df.head(10))
print(f"\nData types:")
print(df.dtypes)
print(f"\nBasic statistics:")
print(df.describe())
print(f"\nMissing values:")
print(df.isnull().sum())

# Save it locally for future use
df.to_csv('sachs_data.csv', index=False)
print("\nSaved dataset to: sachs_data.csv")