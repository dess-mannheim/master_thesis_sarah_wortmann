import pandas as pd
from pathlib import Path

cut_off = 4096

csv_path = Path("token_statistics") / "Token_counts.csv"
df = pd.read_csv(csv_path)
# Ensure numeric
df["token_count"] = pd.to_numeric(df["token_count"], errors="coerce").fillna(0)
# Group by (model, dataset) and sum token_count
grouped = df.groupby(["model", "dataset"])["token_count"].sum()
# Sort by total tokens: smallest → largest
grouped = grouped.sort_values(ascending=True)
# Split into two groups
below_cutoff = grouped[grouped <= cut_off]
above_cutoff = grouped[grouped > cut_off]
# Write output
output_path = Path("token_statistics") / "Token_information_summary.txt"
with output_path.open("w", encoding="utf-8") as f:
    # FIRST HALF: <= cutoff
    for (model, dataset), total in below_cutoff.items():
        f.write(f"{model} - {dataset}: {total}\n")
    # Divider line
    f.write("\n-----------------------------------------------\n\n")
    # SECOND HALF: > cutoff
    for (model, dataset), total in above_cutoff.items():
        f.write(f"{model} - {dataset}: {total}\n")