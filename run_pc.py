# run_pc.py
import os
import pandas as pd
from pgmpy.estimators import PC

os.makedirs("results", exist_ok=True)

# 1) load the binned data
df = pd.read_parquet("data/curated/CICIDS2017_discrete_q5.parquet")

# 2) drop helpers
df = df.drop(columns=["label_text"], errors="ignore")

# 3) we don't want these in the PC graph
drop_cols = {"ts_unix", "label"}
df = df[[c for c in df.columns if c not in drop_cols]]

# 4) keep only columns that are "really discrete"
#    i.e. number of distinct values not too big
max_card = 10      # you can make this 12 or 15
candidates = []
for c in df.columns:
    nun = df[c].nunique(dropna=True)
    if nun <= max_card:
        candidates.append(c)

# if we got too many, cap at 30 for tractability
MAX_PC_VARS = 30
if len(candidates) > MAX_PC_VARS:
    candidates = candidates[:MAX_PC_VARS]

disc = df[candidates].copy()

# 5) fill NA with mode, then FORCE to string (categorical)
for c in disc.columns:
    if disc[c].isna().any():
        m = disc[c].mode(dropna=True)
        fill_val = m.iloc[0] if len(m) else 0
        disc[c] = disc[c].fillna(fill_val)
    # cast to string so pgmpy knows it's discrete
    disc[c] = disc[c].astype(str)

print(f"Running PC on {len(disc.columns)} variables: {disc.columns.tolist()}")

pc = PC(disc)
model = pc.estimate(
    variant="stable",
    max_cond_vars=2,        # smaller -> faster
    ci_test="chi_square",
)

nodes = list(model.nodes())
adj = pd.DataFrame(0, index=nodes, columns=nodes, dtype=int)
for u, v in model.edges():
    adj.loc[u, v] = 1

adj.to_csv("results/pc_adj.csv")
print("PC finished. edges:", len(model.edges()))
