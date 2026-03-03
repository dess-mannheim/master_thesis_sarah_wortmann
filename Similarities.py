# ---------------------------
# Imports
# ---------------------------
import pandas as pd
from pathlib import Path
import json

# ---------------------------
# Maps, templates, and data
# ---------------------------
CLEANED_RESULTS_DIR = Path("data_ranking/cleaned_results")
RESULTS_DIR = Path("data_ranking/results")

# ---------------------------
# Helpers
# ---------------------------
def extract_recommendations (dataset):
    return dataset.filter(regex=r"^Recommendation_")

def recommendation_similarity_control(dataset1, dataset2):
    recommendations1 = extract_recommendations(dataset1)
    recommendations2 = extract_recommendations(dataset2)
    if recommendations1.shape != recommendations2.shape:
        raise ValueError("Datasets have different shapes")
    total_cells = recommendations1.size
    equal_cells = (recommendations1.values == recommendations2.values).sum()
    similarity = 100 * equal_cells / total_cells
    return similarity

def normalize_raw_output(raw):
    if not isinstance(raw, str):
        return ""
    return raw.strip()

def compare_raw_outputs_exact(data_a, data_b):
    if len(data_a) != len(data_b):
        raise ValueError("Datasets have different number of trials")

    identical_trials = 0

    for a, b in zip(data_a, data_b):
        raw_a = normalize_raw_output(a.get("Raw output", ""))
        raw_b = normalize_raw_output(b.get("Raw output", ""))

        if raw_a == raw_b:
            identical_trials += 1

    return {
        "identical_trials": identical_trials,
        "percentage_identical": 100 * identical_trials / len(data_a)
    }



# ---------------------------
# Main
# ---------------------------
dataset1 = "Results_ranking_cleaners_i_m3_Qwen2.5-32B-Instruct_B0B61C8841" 
dataset2 = "Results_ranking_cleaners_i_m3_Qwen2.5-32B-Instruct_B0BS3W6DRM"
dataset1_path = RESULTS_DIR / f"{dataset1}.json"
dataset2_path = RESULTS_DIR / f"{dataset2}.json"


with open (dataset1_path, "r", encoding="utf-8") as f:
    data_a = json.load(f)
with open(dataset2_path, "r", encoding="utf-8") as f:
    data_b = json.load(f)
result = compare_raw_outputs_exact(data_a, data_b)

print(result)

