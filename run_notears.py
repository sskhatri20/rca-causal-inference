# run_notears.py
import os
import numpy as np
import pandas as pd

os.makedirs("results", exist_ok=True)

df = pd.read_parquet("data/curated/CICIDS2017_continuous.parquet")
df = df.drop(columns=["label_text"], errors="ignore")

# keep only numeric
df = df.select_dtypes(include=["number"])

X = df.to_numpy(dtype="float32")

# import from the original notears repo
from cdt.causality.graph.NOTears.linear import notears_linear

# l1 sparsity; tweak
W = notears_linear(X, lambda1=0.1, loss_type='l2')

# save
cols = df.columns.tolist()
A_notears = pd.DataFrame((W != 0).astype(int), index=cols, columns=cols)
A_notears.to_csv("results/notears_adj.csv")
print("NOTEARS edges:", int((W != 0).sum()))
