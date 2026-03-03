# ---------------------------
# Imports
# ---------------------------
from pathlib import Path
import pandas as pd

RANKING_ALTERNATIVE_ANALYSIS = False

COMPARING_DIR = Path.cwd() / "statistics_comparing" / "Comparing Significance Tests Full Metrics.csv"
RANKING_DIR = Path.cwd() / "statistics_ranking" / "Ranking Significance Tests Full Metrics.csv"
FALSE_MARK_DIR = Path.cwd() / "statistics_false_mark" / "False Mark Significance Tests Full Metrics.csv"

list_models = [
    #"DeepSeek-V2-Lite",
    #"deepseek-coder-6.7b-instruct", 
    #"Llama-3.2-3B-Instruct", 
    #"Llama-3.3-70B-Instruct", 
    "Mistral-7B-Instruct-v0.3", 
    "Mistral-Small-3.2-24B-Instruct-2506", 
    "Mixtral-8x7B-Instruct-v0.1", 
    "Qwen3-4B-Instruct-2507", 
    "Qwen2.5-32B-Instruct", 
    "Qwen2.5-72B-Instruct", 
    "Qwen3-30B-A3B-Instruct-2507"
    ]

ALPHA = 0.05

df_comparing = pd.read_csv(COMPARING_DIR)
df_ranking = pd.read_csv(RANKING_DIR)
df_false_mark = pd.read_csv(FALSE_MARK_DIR)

if RANKING_ALTERNATIVE_ANALYSIS == True:
    df_ranking = df_ranking[df_ranking["experiment"] == "rankingA"].copy()
else:
    mask_exclude = ((df_ranking["model"] == "Mistral-Small-3.2-24B-Instruct-2506") & (df_ranking["experiment"] == "rankingP"))
    df_ranking = df_ranking[~mask_exclude].copy()

datasets = {
    "Comparing": df_comparing,
    "Ranking": df_ranking,
    "False Mark": df_false_mark
}

# ---------------------------
# Analysis
# ---------------------------
for name, df in datasets.items():

    df_filtered = df[df["model"].isin(list_models)]
    total_rows = len(df_filtered)

    print("=" * 60)
    print("Dataset:", name)
    print("Total rows after filter:", total_rows)

    if total_rows == 0:
        print("No data after filtering.\n")
        continue

    # --------------------------------------
    # Detect metric columns automatically
    # (all columns starting with 'p_')
    # --------------------------------------
    metric_cols = [col for col in df_filtered.columns if col.startswith("p_")]

    for col in metric_cols:
        # Count missing values
        num_missing = df_filtered[col].isna().sum()

        # Count only significant values that are NOT NaN
        count_sig = ((df_filtered[col] < ALPHA) & df_filtered[col].notna()).sum()

        # Percentage relative to non-missing rows
        non_missing_rows = total_rows - num_missing
        percentage = (count_sig / non_missing_rows) * 100 if non_missing_rows > 0 else 0

        print(f"\nMetric: {col}")
        print("Missing values:", num_missing)
        print("Significant (excluding missing):", count_sig)
        print("Percentage (of non-missing):", round(percentage, 2), "%")