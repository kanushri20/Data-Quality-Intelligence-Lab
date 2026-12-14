import pandas as pd

df = pd.read_csv("results/tables/all_results_combined.csv")
ok = df[df["status"] == "ok"]
print("fits:", len(ok), "| datasets:", ok["dataset"].nunique(),
      "| models:", ok["model"].nunique(), "| scenarios:", ok["scenario"].nunique()) 