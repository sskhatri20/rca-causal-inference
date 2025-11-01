# run_ges.py
import pandas as pd
from pgmpy.estimators import HillClimbSearch
from pgmpy.estimators import K2Score

from pgmpy.estimators import BicScore
import os

os.makedirs("results", exist_ok=True)

df = pd.read_parquet("data/curated/CICIDS2017_continuous.parquet")
df = df.drop(columns=["label_text"], errors="ignore")

hc = HillClimbSearch(df)
model = hc.estimate(scoring_method=BicScore(df))

nodes = list(model.nodes())
A_ges = pd.DataFrame(0, index=nodes, columns=nodes, dtype=int)
for u, v in model.edges():
    A_ges.loc[u, v] = 1
A_ges.to_csv("results/ges_adj.csv")
print("GES edges:", len(model.edges()))
