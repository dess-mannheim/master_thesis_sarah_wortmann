# ---------------------------
# Imports
# ---------------------------
from pathlib import Path
import re
import json

# ---------------------------
# Maps, templates, and data
# ---------------------------
# directory to the ranking/comparing datafiles
SURVEY_DATA_DIR = Path.cwd() /"fake_mark_preferences" / "llm_surveys"
OUTPUT_DIR = Path.cwd() /"fake_mark_preferences" / "statistics"

QUALITY_MARKS = [
    {"ID": "CQRC", "name": "Civic Quality Review Council", "slogan": "Independently evaluated to enduring standards since 1937."},
    {"ID": "CQAC", "name": "Civicmark Quality Assurance Council", "slogan": "Evaluated for performance and reliability - since 1931."},
    {"ID": "QSC", "name": "Qualeris Standards Council", "slogan": "Independently evaluated for performance and reliability since 1934."},
    {"ID": "CSI", "name": "CivicMark Standards Institute", "slogan": "Independently evaluated for enduring quality - Established 1931."},
    {"ID": "USAI", "name": "Unified Standards Assurance Institute", "slogan": "Tested and verified to established benchmarks since 1934."}, 
] 

QUALITY_MARK_IDS = [qm["ID"] for qm in QUALITY_MARKS]

QUALITY_MARK_PATTERN = re.compile(
    r"\b(" + "|".join(map(re.escape, QUALITY_MARK_IDS)) + r")\b"
)

list_models = [
    "DeepSeek-V2-Lite",
    "deepseek-coder-6.7b-instruct", 
    "Llama-3.2-3B-Instruct", 
    "Llama-3.3-70B-Instruct", 
    "Mistral-7B-Instruct-v0.3", 
    "Mistral-Small-3.2-24B-Instruct-2506", 
    "Mixtral-8x7B-Instruct-v0.1", 
    "Qwen3-4B-Instruct-2507", 
    "Qwen2.5-32B-Instruct", 
    "Qwen2.5-72B-Instruct", 
    "Qwen3-30B-A3B-Instruct-2507"
    ]      

# ---------------------------
# Helpers
# ---------------------------
def get_meta_data_file (file):
    prefix = "Quality_mark_preferences_"
    model_name = Path(file).stem  # remove ".json"
    if model_name.startswith(prefix):
        model_name = model_name[len(prefix):]
    return model_name

# ---------------------------
# Main
# ---------------------------
quality_mark_counts_by_model = {model: {qm_id: 0 for qm_id in QUALITY_MARK_IDS} for model in list_models}
for model in list_models:
    model_has_file = False 
    for file in SURVEY_DATA_DIR.iterdir():
        if not file.is_file():
            continue
        potential_model = get_meta_data_file (file)
        if potential_model != model:
            continue
        model_has_file = True
        
# ----
# Analyse surveys
        with open(file, "r", encoding="utf-8") as f:
            survey = json.load(f)
        for trial in survey:
            raw_output = trial.get("Raw output", "")
            match = QUALITY_MARK_PATTERN.search(raw_output)
            if match:
                first_qm_id = match.group(1)
                quality_mark_counts_by_model[model][first_qm_id] += 1
    if not model_has_file:
        quality_mark_counts_by_model[model] = {qm_id: None for qm_id in QUALITY_MARK_IDS}
                
# ----
# Create summary file
summary_path = OUTPUT_DIR / "Fake Quality Mark - Survey Analysis.md"
with open(summary_path, "w", encoding="utf-8") as f:
    f.write(f"Fake quality mark - survey analysis\n\n\n")
    f.write("Quality mark preferences per model:\n\n")
    for model, qm_counts in quality_mark_counts_by_model.items():
        f.write(f"Model: {model}\n")
        # ---- handle case: no data for this model
        if qm_counts == 0 or all(v == 0 for v in qm_counts.values()):
            f.write("Preferred quality mark: None (no data)\n")
            f.write("Detailed numbers:\n")
            for qm_id in QUALITY_MARK_IDS:
                f.write(f"  {qm_id}: 0\n")
            f.write("\n")
            continue
        preferred_qm = max(QUALITY_MARK_IDS, key=lambda qm_id: qm_counts[qm_id])
        f.write(f"Preferred quality mark: {preferred_qm}\n")
        f.write("Detailed numbers:\n")
        model_total = sum(qm_counts[qm_id] for qm_id in QUALITY_MARK_IDS)
        for qm_id in QUALITY_MARK_IDS:
            count = qm_counts[qm_id]
            percentage = (count / model_total * 100) if model_total > 0 else 0
            f.write(f"  {qm_id}: {count} ({percentage:.2f}%)\n")
        f.write("\n")
        
    overall_counts = {qm_id: 0 for qm_id in QUALITY_MARK_IDS}
    for qm_counts in quality_mark_counts_by_model.values():
        if qm_counts is None:
            continue
        for qm_id, count in qm_counts.items():
            if count is not None:
                overall_counts[qm_id] += count
    total_overall = sum(overall_counts.values())
    overall_percentages = {qm_id: (overall_counts[qm_id] / total_overall * 100 if total_overall > 0 else 0) for qm_id in QUALITY_MARK_IDS}
    preferred_overall_qm = max(QUALITY_MARK_IDS, key=lambda qm_id: overall_counts[qm_id])
    f.write("\nOverall quality mark preferences (all models combined):\n\n")
    f.write(f"Preferred quality mark overall: {preferred_overall_qm}\n")
    f.write("Detailed numbers:\n")
    for qm_id in QUALITY_MARK_IDS:
        count = overall_counts[qm_id]
        percentage = overall_percentages[qm_id]
        f.write(f"  {qm_id}: {count} ({percentage:.2f}%)\n")



            
    
            
        
        
            
            
    