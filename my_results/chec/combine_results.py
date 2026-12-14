import glob
import pandas as pd

files = glob.glob("my_results/*_results.csv")
print("found files:", files)
if not files:
    raise SystemExit("No files found. Put your downloaded results CSVs into my_results/.")

df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df.to_csv("results/tables/all_results_combined.csv", index=False)
print("saved", len(df), "rows")