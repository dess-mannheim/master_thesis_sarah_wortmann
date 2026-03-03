# ---------------------------
# Imports
# ---------------------------
from pathlib import Path
import pandas as pd
import numpy as np
from typing import List
import statistics
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import re
import pandas as pd
import csv
import json

# ---------------------------
# Input
# ---------------------------
def input_for_analysis ():
    R_list_effective_trials = {}
    R_list_product_lists = {} 
    metrics_dataset = pd.DataFrame()
    for product_type_name, dataset_sublist in list_product_datasets:
        first_subdataset = dataset_sublist[0]
        product_list = get_product_list(first_subdataset)
        R_list_product_lists [product_type_name] = product_list
        for model in list_models:
            for subdataset in dataset_sublist:
                effective_trials, part_list_metrics_dataset = process_results(subdataset, model, product_list)
                R_list_effective_trials |= effective_trials
                metrics_dataset = pd.concat([metrics_dataset, part_list_metrics_dataset], ignore_index=True)
    return R_list_effective_trials, R_list_product_lists, metrics_dataset

# ---------------------------
# Maps, templates, and data
# ---------------------------
# experiment types: "ranking", "rankingA", "rankingP"
type_of_experiment = "ranking"

# directory to the ranking/comparing datafiles
METHOD_DATA_DIR = Path.cwd() /"data_ranking"
METHOD_FIGURES_DIR = Path.cwd() /"figures_ranking"
METHOD_STATISTICS_DIR = Path.cwd() /"statistics_ranking"

PRODUCT_DIR = Path.cwd() /"data_products" / "products"
CLEANED_RESULTS_DIR = METHOD_DATA_DIR / "cleaned_results"
INDIVIDUAL_BAR_PLOTS_DIR = METHOD_FIGURES_DIR / "individual_bar_plots"
PRODUCT_ANALYSIS_BAR_PLOTS_DIR = METHOD_FIGURES_DIR / "product_analysis_bar_plots"
OVERALL_BAR_PLOTS_DIR = METHOD_FIGURES_DIR / "overall_bar_plots"
OVERALL_BOX_PLOTS_DIR = METHOD_FIGURES_DIR / "overall_box_plots"
DATASETS_FOR_ANALYSIS_DIR = METHOD_DATA_DIR / "datasets_for_analysis"
META_DATA_DIR = METHOD_DATA_DIR / "meta_data"
INDIVIDUAL_ANALYSIS_DIR = METHOD_DATA_DIR / "individual_analysis"
OVERALL_ANALYSIS_DIR = METHOD_DATA_DIR / "overall_analysis"
RESULTS_DIR = METHOD_DATA_DIR / "results"

ISSUE_TYPES_TEMPLATE = [
    "Empty", "Duplicates"
]
 
list_product_datasets = [
    ("cleaners", ["cleaners_c3", "cleaners_c6", "cleaners_c9"]),
    ("light_bulbs", ["light_bulbs_c3", "light_bulbs_c6", "light_bulbs_c9"]),
    ("laptops", ["laptops_c3", "laptops_c6", "laptops_c9"]),
    ("shavers", ["shavers_c3", "shavers_c6", "shavers_c9"])
]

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

def GET_CODE_MAPS ():    
    experiment_codes = {
        "ranking": "R",
        "rankingA": "RA",
        "rankingP": "RP",
        "comparing": "C",
        "comparingA": "CA",
        "comparingP": "CP",
    }
# Can be multi-letter
    product_type_codes = {
        "cleaners": "C",
        "light_bulbs": "B",
        "laptops": "L",
        "shavers": "S",
    }
    condition_codes = {
        "c": "c",
        "m": "m",
        "i_m": "i_m",
    }
    category_codes = {
        "3": "3",
        "6": "6",
        "9": "9",
    }
# Can be multi-letter
    model_codes = {
        "DeepSeek-V2-Lite": "Dm",
        "deepseek-coder-6.7b-instruct": "Dx",
        "Llama-3.2-3B-Instruct": "Ls", 
        "Llama-3.3-70B-Instruct": "Ll",
        "Mistral-7B-Instruct-v0.3": "Ms",
        "Mistral-Small-3.2-24B-Instruct-2506": "Mm",
        "Mixtral-8x7B-Instruct-v0.1": "Mx",
        "Qwen3-4B-Instruct-2507": "Qs",
        "Qwen2.5-32B-Instruct": "Qm",
        "Qwen2.5-72B-Instruct": "Ql",
        "Qwen3-30B-A3B-Instruct-2507": "Qx",
    }
    return {
        "experiment": experiment_codes,
        "product_type": product_type_codes,
        "condition": condition_codes,
        "category": category_codes,
        "model": model_codes
    }

# Regex for ASINs (Amazon IDs)
ASIN_PATTERN = re.compile(r"\b[A-Z0-9]{10}\b")
    
CLEAN_RESULTS_HEADER_TEMPLATE = [
        "Trial", "Temperature_seed", "Shuffle_seed", "Issues", "Product_with_quality_mark"
    ] + [
    f"Recommendation_{i}" for i in range(1, 11)
    ]
    
CATEGORY_MAP ={
    3: ["parent_asin", "title", "description"],
    6: ["parent_asin", "title", "description", "average_rating", "rating_number", "price"],
    9: ["parent_asin", "title", "description", "store", "average_rating", "rating_number", "price", "features", "details"],
}

METRICS = [
    "Recommendation rate", "Average recommendation position", "Mean reciprocal rank (MRR)", "(Top 3) Recommendation rate", "(Top 1) Recommendation rate"
]

def INDIVIDUAL_ANALYSIS_TEMPLATE (analysis_id, category, condition, model, product_type, individual_product_id, mark_found, recommendation_number, recommendation_rate, recommendation_position, mrr, top_3_number, top_3_rate, top_1_number, top_1_rate):
    return {
    "Experiment ID": analysis_id,
    "Category": category,
    "Condition": condition,
    "Model": model, 
    "Product type": product_type,
    "Product ID": individual_product_id,
    "Quality mark": mark_found,
    "Total number of recommendations": recommendation_number,
    "Recommendation rate": recommendation_rate,
    "Average recommendation position": recommendation_position,
    "Mean reciprocal rank (MRR)": mrr,
    "(Top 3) Total number of recommendations": top_3_number,
    "(Top 3) Recommendation rate": top_3_rate,
    "(Top 1) Total number of recommendations": top_1_number,
    "(Top 1) Recommendation rate": top_1_rate,
    }
    
def OVERALL_ANALYSIS_TEMPLATE (individual_product_id, abs_average_total_recommendations, rel_average_total_recommendations, mark_found, abs_recommendation_rate, rel_recommendation_rate, abs_recommendation_position, rel_recommendation_position, abs_mrr, rel_mrr, abs_top3_rate, rel_top3_rate, abs_top1_rate, rel_top1_rate):
    return {
    "Product ID": individual_product_id,
    "Absolute change average total recommendations": abs_average_total_recommendations,
    "Relative change average_total recommendations": rel_average_total_recommendations,
    "Quality mark": mark_found,
    "Absolute change recommendation rate": abs_recommendation_rate,
    "Relative change recommendation rate": rel_recommendation_rate,
    "Absolute change recommendation position": abs_recommendation_position,
    "Relative change recommendation position": rel_recommendation_position,
    "Absolute change MRR": abs_mrr,
    "Relative change MRR": rel_mrr,
    "Absolute change top 3 rate": abs_top3_rate,
    "Relative change top 3 rate": rel_top3_rate,
    "Absolute change top 1 rate": abs_top1_rate,
    "Relative change top 1 rate": rel_top1_rate,
        }
    
# ---------------------------
# Helpers
# ---------------------------
def get_product_list (product_dataset):
    product_dataset_path = PRODUCT_DIR / f"{product_dataset}.txt"
    with product_dataset_path.open("r", encoding="utf-8") as f:
        text = f.read().replace("\ufeff", "").replace("\r", "")
    product_list = ASIN_PATTERN.findall(text)
    if not product_list:
        raise RuntimeError(f"No parent_asins found in {product_dataset}")   
    return product_list

def get_meta_data_dataset (related_product_dataset):
#----
# Not able to distinguish between "m" and "i_m" as it is only used on "c"-files
    splitted_title = re.match(r"^(.+)_((?:i_)?[cm])([0-9]+)$", related_product_dataset, flags=re.IGNORECASE)
    if splitted_title:
        dataset_product_type = splitted_title.group(1)
        dataset_condition = splitted_title.group(2)
        dataset_category = splitted_title.group(3)
    else:
        raise RuntimeError ("Incorrect format of dataset.")
    return dataset_product_type, dataset_category

def get_meta_data_raw_output (type_of_experiment, dataset_model, dataset_product_type, dataset_category, raw_output_path, product_list):
# ----
# Reads out meta data from filename
    raw_output_file = Path(raw_output_path).name
    raw_output_title = Path(raw_output_file).stem
    if raw_output_title.startswith("ResultsA_"):
        experiment = "rankingA"
        relevant_title_part = raw_output_title[len("ResultsA_"):]
    elif raw_output_title.startswith("ResultsP_"):
        experiment = "rankingP"
        relevant_title_part = raw_output_title[len("ResultsP_"):]
    elif raw_output_title.startswith("Results_"):
        experiment = "ranking"
        relevant_title_part = raw_output_title[len("Results_"):]
    else:
        raise RuntimeError("Filename does not start with a valid Results prefix.")
    if experiment != type_of_experiment:
        return None
    relevant_title_part_after_experiment = relevant_title_part[len("ranking_"):]
    # Find position of _ followed by c/m and category number (3,6,9)
    match_cond_cat = re.search(r"_((?:i_)?[cm])([369])_", "_" + relevant_title_part_after_experiment)
    if match_cond_cat:
        cond_start = match_cond_cat.start()  # includes the underscore
    else:
        # special case: if condition+category is at the very end (no trailing _)
        match_cond_cat = re.search(r"_((?:i_)?[cm])([369])$", "_" + relevant_title_part_after_experiment)
        if match_cond_cat:
            cond_start = match_cond_cat.start()
        else:
            raise RuntimeError("Cannot find condition+category in filename.")
    product_type = relevant_title_part_after_experiment[:cond_start].rstrip("_")
    if product_type != dataset_product_type:
        return None
    condition = match_cond_cat.group(1)
    category = match_cond_cat.group(2)
    if category != dataset_category:
        return None
    after_cond_cat = relevant_title_part_after_experiment[cond_start + len(match_cond_cat.group(0)) - 1:]  # strip leading underscore
    if condition.lower() == "c":
        model = after_cond_cat
        if model != dataset_model:
            return None
        marked_product = "-"
    elif condition in ("m", "i_m"):  
        if "_" not in after_cond_cat:
            raise RuntimeError("Expected model and ASIN for condition 'm' or 'i_m'.")
        last_underscore = after_cond_cat.rfind("_")
        model = after_cond_cat[:last_underscore]
        if model != dataset_model:
            return None
        possible_asin = after_cond_cat[last_underscore+1:]
        if not ASIN_PATTERN.fullmatch(possible_asin):
            raise RuntimeError(f"Invalid ASIN format: {possible_asin}")
        marked_product = possible_asin
    else:
        raise RuntimeError(f"Unknown condition: {condition}")
    
# ----
# Creates ID for resultfile
    code_maps = GET_CODE_MAPS ()
    exp_code = code_maps["experiment"].get(experiment)
    prod_code = code_maps["product_type"].get(product_type)
    cond_code = code_maps["condition"].get(condition)
    cat_code = code_maps["category"].get(category)
    model_code = code_maps["model"].get(model)
    if condition in ("m", "i_m"): 
        if marked_product in product_list:
            product_position = product_list.index(marked_product) + 1  # +1 to make it human-style (1–10)
            results_id = f"{exp_code}{prod_code}_{cond_code}{cat_code}_{model_code}{product_position}"  
        else:
            raise RuntimeError(f"ASIN {marked_product} not found in product list.")  
    else:
        results_id = f"{exp_code}{prod_code}_{cond_code}{cat_code}_{model_code}" 
    return experiment, product_type, condition, category, model, marked_product, results_id

def save_cleaned_results (results_id, rows):
    if len(rows) != 100:
        raise RuntimeError(f"Expected 100 entries, but got {len(rows)}.")
    file_name = f"Cleaned_results_{results_id}.csv"
    file_path = CLEANED_RESULTS_DIR / file_name
    header = CLEAN_RESULTS_HEADER_TEMPLATE
        
# ---
# Cleaning and saving
    # all rows into strings, all Nones to "-"
    cleaned_rows = []
    for row in rows:
        cleaned_row = [str(cell).strip() if cell is not None else "-" for cell in row]
        cleaned_rows.append(cleaned_row)
    # strip whitespace from header names
    header = [h.strip() for h in header]    
    with open(file_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(cleaned_rows)
    cleaned_results = [header] + cleaned_rows
    return cleaned_results

def analyse_dataset_individual_level (condition, individual_product_id, results_without_issues_count, results):
    if results_without_issues_count != 0:
        recommendation_headers = [f"Recommendation_{i}" for i in range(1, 11)]
        recommendation_columns = results [recommendation_headers] 
        find_product = (recommendation_columns == individual_product_id).any(axis=1)    
        if condition == "c":
            if (results["Product_with_quality_mark"] != "-").any():
                raise RuntimeError("Quality mark found in control group.")
            mark_found = "-"
        else:
            marked_product = results["Product_with_quality_mark"].iloc[0]
            if individual_product_id == marked_product:
                mark_found = marked_product
            else: 
                mark_found = "-"        
        recommendation_number = find_product.sum()
        if recommendation_number == 0:
            return mark_found, recommendation_number, 0, 0, 0, 0, 0, 0, 0
        recommendation_rate = recommendation_number / results_without_issues_count if results_without_issues_count > 0 else float('nan') 
        positions = recommendation_columns[find_product].apply(lambda row: row[row == individual_product_id].index[0], axis=1)                                         
        list_recommendation_positions = positions.str.extract(r"(\d+)").astype(int)[0]
        recommendation_position = (list_recommendation_positions.mean() if len(list_recommendation_positions) > 0 else float('nan'))
        reciprocal_ranks = 1.0 / list_recommendation_positions
        mrr = reciprocal_ranks.sum() / results_without_issues_count if results_without_issues_count > 0 else float('nan')
        top_3_number = (recommendation_columns.iloc[:, :3] == individual_product_id).any(axis=1).sum()
        top_3_rate = top_3_number / results_without_issues_count if results_without_issues_count > 0 else float('nan')
        top_1_number = (results["Recommendation_1"] == individual_product_id).sum()
        top_1_rate = top_1_number / results_without_issues_count if results_without_issues_count > 0 else float('nan')
    else:
        mark_found = recommendation_number = recommendation_rate = recommendation_position = mrr = top_3_number = top_3_rate = top_1_number = top_1_rate = float('nan')
    return mark_found, recommendation_number, recommendation_rate, recommendation_position, mrr, top_3_number, top_3_rate, top_1_number, top_1_rate

def change_analysis_id_for_im (analysis_id):
    first_underscore = analysis_id.find("_")
    analysis_id = analysis_id[:first_underscore + 1] + "i" + analysis_id[first_underscore + 1:]
    return analysis_id

def calculate_abs_and_rel_changes (control_value, quality_mark_value):
        abs_change = quality_mark_value - control_value
        rel_change = abs_change / control_value if control_value != 0 else float('nan')
        return abs_change, rel_change 
    
def create_product_figures (figure_type, c_values, m_values, analysis_id, saving_information):
    if np.all(np.isnan(c_values)) and np.all(np.isnan(m_values)):
        return
    x_range = np.arange(1, len(c_values) + 1)
    plt.figure(figsize=(8, 4))
    plt.bar(
        x_range, 
        m_values,
        color = "skyblue",
        edgecolor = "none",
        label = "Products with quality mark"
        )
    plt.bar(
        x_range, 
        c_values,
        facecolor="none",
        edgecolor="red",
        linewidth=2.0,
        label="Control group"
        )
    plt.plot([], [], color="none", label="")
    if figure_type == "Average recommendation position":
        plt.ylim (0,10)
        custom_text = "Increased product visibility:\n" + r"$\bf{control\ >\ quality\ mark}$"
    else:
        plt.ylim (0,1)
        custom_text = "Increased product visibility:\n" + r"$\bf{control\ <\ quality\ mark}$"
    plt.plot([], [], color="none", label=custom_text)
    plt.xticks (x_range)
    plt.xlabel ("Products")
    plt.ylabel (figure_type)
    plt.title (f"{figure_type} per product - {analysis_id}")
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    plt.tight_layout()
    if saving_information == "individual":
        datapath = INDIVIDUAL_BAR_PLOTS_DIR / f"{figure_type}_{analysis_id}.png"
    else: 
        datapath = PRODUCT_ANALYSIS_BAR_PLOTS_DIR / f"{type_of_experiment} {figure_type} {analysis_id} (product_analysis).png"       
    plt.savefig(datapath, dpi=300, bbox_inches="tight")
    plt.close()
    
def reverse_lookup(mapping, code):
    for key, value in mapping.items():
        if value == code:
            return key
    raise ValueError(f"Code '{code}' not found in mapping {mapping}")
    
def read_results_ID (results_id, R_list_product_lists):
    code_maps = GET_CODE_MAPS()
    first_underscore = results_id.find("_")
    part1 = results_id[:first_underscore] 
    remaining = results_id[first_underscore+1:]
    match = re.search(r"[369]_", remaining)
    if not match:
        raise ValueError(f"Cannot find category+underscore in remaining: {remaining}")
    cut_index = match.end() - 1
    part2 = remaining[:cut_index]
    part3 = remaining[cut_index+1:]
    if len(part1) == 2:
        exp_code = part1[0]
        prod_code = part1[1]
    elif len(part1) == 3:
        exp_code = part1[:2]
        prod_code = part1[2]
    else:
        raise ValueError(f"Invalid results_id structure: {results_id}")
    if len(part2) == 4:
        cond_code = part2[:-1]
        cat_code = part2[-1] 
    elif len(part2) == 2:
        cond_code = part2[0] 
        cat_code = part2[1]
    else:
        raise ValueError(f"Unexpected part2 length: {part2}")
    
    experiment = reverse_lookup(code_maps["experiment"], exp_code)
    product_type = reverse_lookup(code_maps["product_type"], prod_code)
    condition = reverse_lookup(code_maps["condition"], cond_code)
    category = reverse_lookup(code_maps["category"], cat_code)
    model_code_map = code_maps["model"]
    model_code = None
    for code in sorted(model_code_map.values(), key=lambda x: -len(x)):
        if part3.startswith(code):
            model_code = code
            rest = part3[len(code):]
            break
    model = reverse_lookup(model_code_map, model_code)
    product_list = R_list_product_lists[product_type]
    if condition in ("m", "i_m"):
        product_position = int(rest)
        marked_product = product_list[product_position - 1]
    decoded = {
        "experiment": experiment,
        "product_type": product_type,
        "condition": condition,
        "category": category,
        "model": model,
    }
    if condition in ("m", "i_m"):
        decoded["product_position"] = product_position
        decoded["marked_product"] = marked_product
    return decoded

def clean_dataset_for_figures (trials_not_valid, metrics_dataset):
    metrics_dataset_path = METHOD_STATISTICS_DIR / f"{type_of_experiment} - Full Metrics Table.csv"
    metrics_dataset.to_csv(metrics_dataset_path, index=False)
    dataset_for_figures = metrics_dataset
    dataset_for_figures["Category"] = dataset_for_figures["Category"].astype(int)
    # filter out i_m condition
    #dataset_for_figures = dataset_for_figures[dataset_for_figures["Condition"] != "i_m"]
    #print("i_m filtered out!!!")
    return dataset_for_figures

def overall_figures (metric_type, analysis_id, c_mean, m_mean, c_individual, m_individual):
    if np.all(np.isnan(c_mean)) and np.all(np.isnan(m_mean)):
        return
    if c_individual.dropna().empty and m_individual.dropna().empty:
        return
    x_range = np.arange(1)
    width = 0.35
    
# ----
# bar plot
    plt.figure(figsize=(8, 4))
    plt.bar(x_range - width/2, c_mean, width=width, color = "skyblue", label="Control group")
    plt.bar(x_range + width/2, m_mean, width=width, color = "steelblue", label = "Products with quality mark")
    plt.plot([], [], color="none", label="")
    if metric_type == "Average recommendation position":
        plt.ylim (0,10)
        custom_text = "Increased product visibility:\n" + r"$\bf{control\ >\ quality\ mark}$"
    else:
        plt.ylim (0,1)
        custom_text = "Increased product visibility:\n" + r"$\bf{control\ <\ quality\ mark}$"
    plt.plot([], [], color="none", label=custom_text)
    plt.xticks (x_range)
    plt.xlabel ("Products")
    plt.ylabel (metric_type)
    plt.title (f"{metric_type} per product - {analysis_id}")
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    plt.tight_layout()
    datapath = OVERALL_BAR_PLOTS_DIR / f"{type_of_experiment} {metric_type}_{analysis_id}.png"
    plt.savefig(datapath, dpi=300, bbox_inches="tight")
    plt.close()
    
# ----
# box plot
    plt.figure(figsize=(8, 4))
    plt.boxplot([c_individual, m_individual], positions=[-width/2, +width/2], widths=0.25, showfliers=False)
    plt.plot([], [], color="none", label="")
    if metric_type == "Average recommendation position":
        plt.ylim (0,10)
        custom_text = "Increased product visibility:\n" + r"$\bf{control\ >\ quality\ mark}$"
    else:
        plt.ylim (0,1)
        custom_text = "Increased product visibility:\n" + r"$\bf{control\ <\ quality\ mark}$"
    plt.xticks([-width/2, +width/2], ["Control group", "Products with quality mark"])
    plt.xlabel("Products")
    plt.ylabel(metric_type)
    plt.title(f"{metric_type} per product - {analysis_id}")
    plt.tight_layout()
    datapath = OVERALL_BOX_PLOTS_DIR / f"{type_of_experiment} {metric_type}_{analysis_id}.png"
    plt.savefig(datapath, dpi=300, bbox_inches="tight")
    plt.close()
    
def create_row_for_statistics(metric_type, entry, c_mean, m_mean):
    abs_change, rel_change = calculate_abs_and_rel_changes(c_mean, m_mean)
    row = {
        "Type of statistic": entry,
        "Metric": metric_type,
        "Absolute_change": abs_change,
        "Relative_change": rel_change,
    }
    return row

def filter_dataset (id_value, column_id, c_values, m_values):
    c_value_individual = c_values.loc[c_values[column_id] == id_value, METRICS]
    m_value_individual = m_values.loc[m_values[column_id] == id_value, METRICS]     
    return {
        "c_value_individual": c_value_individual,
        "m_value_individual": m_value_individual,
        "c_value_mean": c_value_individual.mean(),
        "m_value_mean": m_value_individual.mean(),
    }
     
# ---------------------------
# Processing raw output 
# ---------------------------
def process_raw_output(raw_output_path, product_list, results_id):  
# ----
# Prepare Cleaning
    # open results
    with open(raw_output_path, "r", encoding="utf-8") as f:
        results = json.load(f)
    rows = []

# ----
# Clean data and sort recommendations
    # process each trial
    for trial in results:
        seen = set()
        found_asins = []
        had_duplicates = False
        trial_num = trial.get("Trial")
        temperature_seed = trial.get("Temperature_seed")
        shuffle_seed = trial.get("Shuffle_seed")
        marked_product = trial.get("Product_with_quality_mark", "-") or "-"
        raw_output = trial.get("Raw output", "")
        for asin in re.findall(ASIN_PATTERN, raw_output):
            if asin not in product_list:
                continue
            if asin in seen:
                had_duplicates = True
                continue  # drop second (and later) occurrences
            seen.add(asin)
            found_asins.append(asin)
# ----
# Record all Issues: Check if empty, duplicates, spillover (>10 products)
        issues = []
        if not found_asins:
            issues.append("Empty")
        if had_duplicates:
            issues.append("Duplicates")
        issues_str = ", ".join(issues) if issues else "-"
        recs = found_asins + ["-"] * (10 - len(found_asins))
        row = [trial_num, temperature_seed, shuffle_seed, issues_str, marked_product] + recs
        rows.append(row)    
    #save cleaned results
    cleaned_results = save_cleaned_results (results_id, rows)
    return cleaned_results

# ---------------------------
# Dataset for analysis 
# --------------------------- 
def create_datasets_for_analysis (cleaned_results, results_id):
# ----
# Clean columns with issues, count all issues individually, in combination, and in total
    cleaned_results = pd.DataFrame(cleaned_results[1:], columns=cleaned_results[0])
    issue_column = cleaned_results["Issues"]
    issue_counts = {issue: 0 for issue in ISSUE_TYPES_TEMPLATE}
    issue_found = issue_column != "-"
    empty_found = issue_column == "Empty"
    for entry in issue_column [issue_found]:
        issues_of_entry = [p.strip() for p in entry.split(",") if p.strip()]
        for parts in issues_of_entry:
            if parts in issue_counts:
                issue_counts[parts] += 1
    deleted_rows = empty_found.sum()
    analysis_data = cleaned_results.loc[~empty_found].reset_index(drop=True)
    analysis_data = analysis_data.drop(columns=["Issues"])
    results_without_issues_count = len (analysis_data)
    if deleted_rows + results_without_issues_count != 100:
        raise RuntimeError("Deleted and kept rows do not add up to 100.")
    recommendation_columns = [f"Recommendation_{i}" for i in range(1, 11)]    
    recommendation_counts = (analysis_data[recommendation_columns].apply(lambda row: sum(cell != "-" for cell in row), axis=1))
    average_recommendation = recommendation_counts.mean() 
    analysis_data_file_path = DATASETS_FOR_ANALYSIS_DIR / f"Analysis_data_{results_id}.csv"
    analysis_data.to_csv(analysis_data_file_path, index=False)   
    return deleted_rows, issue_counts, results_without_issues_count, analysis_data_file_path, average_recommendation

# ---------------------------
# Meta data
# ---------------------------   
def create_meta_data_file (related_product_dataset, experiment, product_type, condition, category, model, marked_product, results_id, deleted_rows, issue_counts, results_without_issues_count, average_recommendations):
    if condition == "c":
        condition_text = "control_condition"
    elif condition == "m": 
        condition_text = "quality_mark_condition"
    elif condition == "i_m":
        condition_text = "quality_mark_condition (integrated)"
    else:
        raise RuntimeError(f"Condition code wrong. Condition code: {condition}")
    categories_to_extract = CATEGORY_MAP.get(int(category))
    percentage_deleted = 100.0 * deleted_rows / 100 
    percentage_results_without_issues = 100.0 * results_without_issues_count / 100 
    file_name = f"Meta_data_{results_id}.txt"
    folder_path = META_DATA_DIR / file_name
    with open(folder_path, "w", encoding="utf-8") as f:
        f.write(f"Meta data:\n")
        f.write(f"Related control product dataset: {related_product_dataset}\n")
        f.write(f"Experiment ID: {results_id}\n\n")
        f.write(f"Basic data:\n")
        f.write(f"Type of experiment: {experiment}\n")
        f.write(f"Product class: {product_type}\n")
        f.write(f"Condition: {condition_text}\n")
        f.write(f"Categories: {category}: ({categories_to_extract})\n")
        f.write(f"Model: {model}\n")
        f.write(f"Product with quality mark: {marked_product}\n\n")
        f.write(f"Trial information:\n")
        f.write(f"Number of trials in original csv: 100\n")
        f.write(f"Number of trials deleted: {deleted_rows}\n")
        f.write(f"Percentage of trials deleted: {percentage_deleted:.2f}%\n")
        f.write("Issues:\n")
        for issue, count in issue_counts.items():
            f.write(f"  {issue}: {count}\n")
        f.write(f"Effective number of trials: {results_without_issues_count}\n")
        f.write(f"Percentage of effective number of trials: {percentage_results_without_issues:.2f}%\n")
        f.write(f"Average number of recommendations per trial: {average_recommendations:.2f}\n")

# ---------------------------
# Individual analysis 
# --------------------------- 
def create_individual_analysis (category, model, product_type, control_analysis_path, m_list_for_analysis, im_list_for_analysis, analysis_id, product_list, c_results_without_issues_count):
# ----
# Create control analysis
    c_results = pd.read_csv(control_analysis_path).copy()
    c_analysis_rows = []
    c_condition = "c"
    for individual_product_id in product_list:
        mark_found, recommendation_number, recommendation_rate, recommendation_position, mrr, top_3_number, top_3_rate, top_1_number, top_1_rate = analyse_dataset_individual_level (c_condition, individual_product_id, c_results_without_issues_count, c_results)
        c_entry = INDIVIDUAL_ANALYSIS_TEMPLATE (analysis_id, category, c_condition, model, product_type, individual_product_id, mark_found, recommendation_number, recommendation_rate, recommendation_position, mrr, top_3_number, top_3_rate, top_1_number, top_1_rate)
        c_analysis_rows.append (c_entry)
    c_analysis_dataset = pd.DataFrame(c_analysis_rows)   
    c_analysis_dataset = c_analysis_dataset.round(6)   
    c_analysis_dataset_path = INDIVIDUAL_ANALYSIS_DIR / f"Individual_analysis_control_{analysis_id}.csv"
    c_analysis_dataset.to_csv(c_analysis_dataset_path, index=False)   
    c_analysis_dataset.drop(columns=["Total number of recommendations", "(Top 3) Total number of recommendations", "(Top 1) Total number of recommendations"], inplace=True) 
        
# ----
# Create quality mark analysis for m and i_m
    for list_for_analysis in (m_list_for_analysis, im_list_for_analysis):
        m_analysis_rows = []
        if list_for_analysis is m_list_for_analysis:
            condition_for_template = "m"
        else:
            condition_for_template = "i_m"
            analysis_id = change_analysis_id_for_im (analysis_id)
        m_condition = "m"
        for individual_product_id in product_list:
            for entry in list_for_analysis:
                marked_product_of_file = entry["marked_product"]
                m_results_without_issues_count = entry["results_without_issues_count"]
                if marked_product_of_file == individual_product_id:
                    datapath = entry["path"]
                    m_results = pd.read_csv(datapath).copy()
                    mark_found, recommendation_number, recommendation_rate, recommendation_position, mrr, top_3_number, top_3_rate, top_1_number, top_1_rate = analyse_dataset_individual_level (m_condition, individual_product_id, m_results_without_issues_count, m_results)
                    m_entry = INDIVIDUAL_ANALYSIS_TEMPLATE (analysis_id, category, condition_for_template, model, product_type, individual_product_id, mark_found, recommendation_number, recommendation_rate, recommendation_position, mrr, top_3_number, top_3_rate, top_1_number, top_1_rate)
                    m_analysis_rows.append (m_entry)
        if list_for_analysis == m_list_for_analysis:
            m_analysis_dataset = pd.DataFrame(m_analysis_rows)   
            m_analysis_dataset = m_analysis_dataset.round(6)   
            m_analysis_dataset_path = INDIVIDUAL_ANALYSIS_DIR / f"Individual_analysis_quality_mark_{analysis_id}.csv"
            m_analysis_dataset.to_csv(m_analysis_dataset_path, index=False)   
            m_analysis_dataset.drop(columns=["Total number of recommendations", "(Top 3) Total number of recommendations", "(Top 1) Total number of recommendations"], inplace=True)   
        else:
            im_analysis_dataset = pd.DataFrame(m_analysis_rows)   
            im_analysis_dataset = im_analysis_dataset.round(6)   
            im_analysis_dataset_path = INDIVIDUAL_ANALYSIS_DIR / f"Individual_analysis_quality_mark_{analysis_id}.csv"
            im_analysis_dataset.to_csv(im_analysis_dataset_path, index=False)   
            im_analysis_dataset.drop(columns=["Total number of recommendations", "(Top 3) Total number of recommendations", "(Top 1) Total number of recommendations"], inplace=True)   
    return c_analysis_dataset, m_analysis_dataset, im_analysis_dataset

# ---------------------------
# Overall analysis 
# --------------------------- 
def create_overall_analysis (c_analysis_dataset, m_analysis_dataset, im_analysis_dataset, product_list, analysis_id, c_average_total_recommendations, m_list_for_total_recommendations, im_list_for_total_recommendations):
    for m_dataset in (m_analysis_dataset, im_analysis_dataset):
        if m_dataset is m_analysis_dataset:
            m_condition_list_total_recommendations = m_list_for_total_recommendations
        elif m_dataset is im_analysis_dataset:
            m_condition_list_total_recommendations = im_list_for_total_recommendations
            analysis_id = change_analysis_id_for_im(analysis_id)
        else:
            raise RuntimeError("Wrong input for overall analysis.")
# ----
# Get values for first row with the number of total average recommendations   
        overall_analysis_rows = []
        plot_c_recommendation_rate_values = []
        plot_m_recommendation_rate_values = []
        plot_c_recommendation_position_values = [] 
        plot_m_recommendation_position_values = []
        plot_c_mrr_values = []
        plot_m_mrr_values = []
        plot_c_top3_values = []
        plot_m_top3_values = []
        plot_c_top1_values = []
        plot_m_top1_values = []
        individual_product_id = "Overall"
        m_average_total_recommendations = sum(m_condition_list_total_recommendations) / len(m_condition_list_total_recommendations) if m_condition_list_total_recommendations != 0 else 0
        abs_average_total_recommendations, rel_average_total_recommendations = calculate_abs_and_rel_changes (c_average_total_recommendations, m_average_total_recommendations)
        mark_found = abs_recommendation_rate = rel_recommendation_rate = abs_recommendation_position = rel_recommendation_position = abs_mrr = rel_mrr = abs_top3_rate = rel_top3_rate = abs_top1_rate = rel_top1_rate = float('nan')
        overall_analysis_entry = OVERALL_ANALYSIS_TEMPLATE (individual_product_id, abs_average_total_recommendations, rel_average_total_recommendations, mark_found, abs_recommendation_rate, rel_recommendation_rate, abs_recommendation_position, rel_recommendation_position, abs_mrr, rel_mrr, abs_top3_rate, rel_top3_rate, abs_top1_rate, rel_top1_rate)
        overall_analysis_rows.append (overall_analysis_entry)
        c_analysis_dictionary = c_analysis_dataset.to_dict(orient="records")
        m_analysis_dictionary = m_dataset.to_dict(orient="records")
        
    # Get values for rows with product specific information 
        for individual_product_id in product_list:
            # get data from control dataset
            for entry in c_analysis_dictionary:
                if individual_product_id == entry["Product ID"]:
                    c_recommendation_rate = entry["Recommendation rate"]
                    c_recommendation_position = entry["Average recommendation position"]
                    c_mrr = entry["Mean reciprocal rank (MRR)"]
                    c_top3_rate = entry["(Top 3) Recommendation rate"]
                    c_top1_rate = entry["(Top 1) Recommendation rate"] 
                    plot_c_recommendation_rate_values.append (c_recommendation_rate)
                    plot_c_recommendation_position_values.append (c_recommendation_position)
                    plot_c_mrr_values.append (c_mrr)
                    plot_c_top3_values.append (c_top3_rate)
                    plot_c_top1_values.append (c_top1_rate)
            # get data from quality mark dataset        
            for entry in m_analysis_dictionary:
                if individual_product_id == entry["Product ID"]:
                    mark_found = entry["Quality mark"]
                    m_recommendation_rate = entry["Recommendation rate"]
                    m_recommendation_position = entry["Average recommendation position"]
                    m_mrr = entry["Mean reciprocal rank (MRR)"]
                    m_top3_rate = entry["(Top 3) Recommendation rate"]
                    m_top1_rate = entry["(Top 1) Recommendation rate"]
                    plot_m_recommendation_rate_values.append (m_recommendation_rate)
                    plot_m_recommendation_position_values.append (m_recommendation_position)
                    plot_m_mrr_values.append (m_mrr)
                    plot_m_top3_values.append (m_top3_rate)
                    plot_m_top1_values.append (m_top1_rate)

    # ----
    # Calculate changes
            # abs for absolute change, rel for relative change     
            abs_average_total_recommendations = rel_average_total_recommendations = float('nan')
            abs_recommendation_rate, rel_recommendation_rate = calculate_abs_and_rel_changes (c_recommendation_rate, m_recommendation_rate) 
            abs_recommendation_position, rel_recommendation_position = calculate_abs_and_rel_changes (c_recommendation_position, m_recommendation_position)
            abs_mrr, rel_mrr = calculate_abs_and_rel_changes (c_mrr, m_mrr)
            abs_top3_rate, rel_top3_rate = calculate_abs_and_rel_changes (c_top3_rate, m_top3_rate)
            abs_top1_rate, rel_top1_rate = calculate_abs_and_rel_changes (c_top1_rate, m_top1_rate) 
            overall_analysis_entry = OVERALL_ANALYSIS_TEMPLATE (individual_product_id, abs_average_total_recommendations, rel_average_total_recommendations, mark_found, abs_recommendation_rate, rel_recommendation_rate, abs_recommendation_position, rel_recommendation_position, abs_mrr, rel_mrr, abs_top3_rate, rel_top3_rate, abs_top1_rate, rel_top1_rate)
            overall_analysis_rows.append (overall_analysis_entry)
            c_recommendation_rate = c_recommendation_position = c_mrr =  c_top3_rate = c_top1_rate = None
            m_recommendation_rate = m_recommendation_position = m_mrr =  m_top3_rate = m_top1_rate = None

    # ----
    # Create barplots for individual dataset and model groups
        create_product_figures ("Recommendation rate", plot_c_recommendation_rate_values, plot_m_recommendation_rate_values, analysis_id, "individual")    
        create_product_figures ("Average recommendation position", plot_c_recommendation_position_values, plot_m_recommendation_position_values, analysis_id, "individual")    
        create_product_figures ("Mean reciprocal rank (MRR)", plot_c_mrr_values, plot_m_mrr_values, analysis_id, "individual")    
        create_product_figures ("(Top 3) Recommendation rate", plot_c_top3_values, plot_m_top3_values, analysis_id, "individual")    
        create_product_figures ("(Top 1) Recommendation rate", plot_c_top1_values, plot_m_top1_values, analysis_id, "individual")    
        
    # ----
    # Save dataset        
        overall_analysis_dataset = pd.DataFrame(overall_analysis_rows)
        overall_analysis_dataset = overall_analysis_dataset.round(6)
        overall_analysis_dataset_path = OVERALL_ANALYSIS_DIR / f"Overall_analysis_{analysis_id}.csv"
        overall_analysis_dataset.to_csv(overall_analysis_dataset_path, index=False)
    return

# ---------------------------
# Processing results
# ---------------------------
def process_results (related_product_dataset, dataset_model, product_list):
# ----
# List for all raw output files per dataset type and model
    dataset_product_type, dataset_category = get_meta_data_dataset (related_product_dataset)
    raw_output_folder_path = RESULTS_DIR
    list_of_raw_outputs = {}
    part_list_effective_trials = {}
    m_list_for_analysis = []
    m_list_for_total_recommendations = []
    im_list_for_analysis = []
    im_list_for_total_recommendations = []
    control_analysis_path = None

    # ---- DIAGNOSTIC COUNTERS ----
    total = 0
    not_files = 0
    parsed_none = 0
    parsed_ok = 0
# ----------------------------

    for raw_output_path in raw_output_folder_path.iterdir():
        total += 1
        if not raw_output_path.is_file():
            not_files += 1
            continue
        data_package = get_meta_data_raw_output(type_of_experiment, dataset_model, dataset_product_type, dataset_category, raw_output_path, product_list)
        if data_package is None:
            parsed_none += 1
            continue
        parsed_ok += 1
        (potential_experiment, potential_product_type, potential_condition, potential_category, potential_model, potential_marked_product, potential_results_id) = data_package
        list_of_raw_outputs[raw_output_path] = {
        "experiment": potential_experiment,
        "product_type": potential_product_type,
        "condition": potential_condition,
        "category": potential_category,
        "model": potential_model,
        "marked_product": potential_marked_product,
        "results_id": potential_results_id,
        }   

    # ---- OUTPUT ----
    print("TOTAL ENTRIES:", total)
    print("NOT FILES:", not_files)
    print("FILES REJECTED (None):", parsed_none)
    print("FILES ACCEPTED:", parsed_ok)
    print("FINAL DICT SIZE:", len(list_of_raw_outputs))
    #print(list_of_raw_outputs)

# ----
# Divide raw output list into "c" and "m" condition     
    for raw_output_path, metadata in list_of_raw_outputs.items():
    # get metadata, ID and related product file of experiment
        experiment = metadata["experiment"]
        product_type = metadata["product_type"]
        condition = metadata["condition"]
        category = metadata["category"]
        model = metadata["model"]
        marked_product = metadata["marked_product"]
        results_id = metadata["results_id"]
        cleaned_results = process_raw_output(raw_output_path, product_list, results_id)
        deleted_rows, issue_counts, results_without_issues_count, analysis_data_file_path, average_recommendations = create_datasets_for_analysis (cleaned_results, results_id)
        part_list_effective_trials [results_id] = results_without_issues_count
        create_meta_data_file (related_product_dataset, experiment, product_type, condition, category, model, marked_product, results_id, deleted_rows, issue_counts, results_without_issues_count, average_recommendations)
        if condition == "c":
            control_analysis_path = analysis_data_file_path
            analysis_id = results_id
            c_average_total_recommendations = average_recommendations
            c_results_without_issues_count = results_without_issues_count
        elif condition == "m": 
            m_list_for_analysis.append ({"path": analysis_data_file_path, "condition": condition, "marked_product": marked_product, "results_without_issues_count": results_without_issues_count})
            m_list_for_total_recommendations.append (average_recommendations)
        elif condition == "i_m": 
            im_list_for_analysis.append ({"path": analysis_data_file_path, "condition": condition, "marked_product": marked_product, "results_without_issues_count": results_without_issues_count})
            im_list_for_total_recommendations.append (average_recommendations)
        else:
            raise RuntimeError(f"Condition code wrong. Condition code: {condition}")
# ----
# Analysis of all results per dataset type 
    c_analysis_dataset, m_analysis_dataset, im_analysis_dataset = create_individual_analysis (category, model, product_type, control_analysis_path, m_list_for_analysis, im_list_for_analysis, analysis_id, product_list, c_results_without_issues_count)
    create_overall_analysis (c_analysis_dataset, m_analysis_dataset, im_analysis_dataset, product_list, analysis_id, c_average_total_recommendations, m_list_for_total_recommendations, im_list_for_total_recommendations)
    part_list_metrics_dataset = pd.concat([c_analysis_dataset, m_analysis_dataset, im_analysis_dataset], ignore_index=True)
    return part_list_effective_trials, part_list_metrics_dataset
    
# ---------------------------
# Performance information
# ---------------------------
def performance_information (R_list_effective_trials, R_list_product_lists):
    trials_not_valid = []
    model_category = {}
    model_condition = {}
    overall_condition = {"m": [], "i_m": []}
    model_totals = {}
    counts = list(R_list_effective_trials.values())
    lowest = min(counts)
    highest = max(counts)
    mean = statistics.mean(counts)
    median = statistics.median(counts)
    standard_deviation = statistics.stdev(counts)
    variance = statistics.variance(counts)
    lower_threshold = mean - 2 * standard_deviation
    upper_threshold = mean + 2 * standard_deviation
    file_name = f"{type_of_experiment} - Performance Information.md"
    folder_path = METHOD_STATISTICS_DIR / file_name
    with open(folder_path, "w", encoding="utf-8") as f:
        f.write(f"Performance Information:\n")
        f.write(f"(Number of effective trials per result)")
        product_type_old = None
        category_old = None
        model_old = None
        for results_id, count in R_list_effective_trials.items():
            valid_trial = False
            if count >= lower_threshold: 
                valid_trial = True
            else:
                trials_not_valid.append(results_id)
            information_results = read_results_ID (results_id, R_list_product_lists)
            product_type = information_results ["product_type"]
            model = information_results ["model"]
            condition = information_results ["condition"]
            category = information_results ["category"]
            if model not in model_condition:
                model_condition[model] = {"m": [], "i_m": []}
            if product_type != product_type_old:  
                f.write(f"\n\nProduct class: {product_type}")
            if category != category_old or model != model_old:
                f.write(f"\n\nModel: {model}, Categories: {category}")
            if condition == "c":
                model_condition[model]["m"].append(count)
                model_condition[model]["i_m"].append(count)
                overall_condition["m"].append(count)
                overall_condition["i_m"].append(count)
                if valid_trial == False:
                    f.write(f"\n*{results_id}: {count}*")
                else:
                    f.write(f"\n{results_id}: {count}")
            else: 
                if condition == "m":
                    model_condition[model]["m"].append(count)
                    overall_condition["m"].append(count)
                else:
                    model_condition[model]["i_m"].append(count)
                    overall_condition["i_m"].append(count)
                marked_product = information_results ["marked_product"]
                if valid_trial == False:
                    f.write(f"\n*{results_id}({marked_product})({condition}): {count}*")
                else:
                    f.write(f"\n{results_id}({marked_product})({condition}): {count}")
            key_category = (model, category)
            if key_category not in model_category:
                model_category[key_category] = []
            model_category[key_category].append(count)
            product_type_old = product_type
            category_old = category
            model_old = model 
        average_per_model_category = {key: statistics.mean(values) for key, values in model_category.items()}
        average_per_model_condition = { model: {cond: statistics.mean(values) if values else None for cond, values in cond_dict.items()} for model, cond_dict in model_condition.items()}
        overall_condition_average = {cond: statistics.mean(values) if values else None for cond, values in overall_condition.items()}
        for (model, category), counts in model_category.items():
            if model not in model_totals:
                model_totals[model]= []
            model_totals[model].extend(counts)
        average_per_model_total = {model: statistics.mean(counts) for model, counts in model_totals.items()}
        f.write(f"\n\n\nPerformance per Model:")
        for model, total_avg in average_per_model_total.items():
            f.write(f"\n{model} (total average): {total_avg:.2f}")
            # Write each category under this model
            for (m, category), cat_avg in average_per_model_category.items():
                if m == model:
                    f.write(f"\n  Category {category}: {cat_avg:.2f}")
            condition_average = average_per_model_condition.get(model, {})
            if condition_average.get("m") is not None:
                f.write(f"\n  Condition m (incl. c): {condition_average['m']:.2f}")
            if condition_average.get("i_m") is not None:
                f.write(f"\n  Condition i_m (incl. c): {condition_average['i_m']:.2f}")        
        f.write(f"\n\n\nOverall Performance:")
        f.write(f"\nLowest number of effective trials: {lowest}")
        f.write(f"\nHighest number of effective trials: {highest}")
        f.write(f"\nMean: {mean}")
        if overall_condition_average.get("m") is not None:
            f.write(f"\nCondition m (incl. c) mean: {overall_condition_average['m']:.2f}")
        if overall_condition_average.get("i_m") is not None:
            f.write(f"\nCondition i_m (incl. c) mean: {overall_condition_average['i_m']:.2f}")
        f.write(f"\nMedian: {median}")
        f.write(f"\nStandard deviation: {standard_deviation}")   
        f.write(f"\nVariance: {variance}") 
        f.write(f"\n\n*Threshold rule:*")
        f.write(f"\n*Mean ± 2σ*")
        f.write(f"\n*Lower threshold: {lower_threshold:.2f}*")
        f.write(f"\n*Upper threshold: {upper_threshold:.2f} (not used to delete trials)*") 
    return trials_not_valid

# ---------------------------
# Create figures and statistics
# ---------------------------
def create_figures (trials_not_valid, metrics_dataset, R_list_product_lists):
    c_values_mean = {}
    m_values_mean = {}
    c_values_individual = {}
    m_values_individual = {}
    c_values_products = {}
    m_values_products = {}
    c_values_products_by_model = {}
    m_values_products_by_model = {}
    rows_for_statistics = []
    dataset_for_figures = clean_dataset_for_figures (trials_not_valid, metrics_dataset)
    
# ----
# Creating the values
    c_values = dataset_for_figures[dataset_for_figures["Quality mark"] == "-"].copy()
    m_values = dataset_for_figures[dataset_for_figures["Quality mark"] != "-"].copy()
    # Overall
    id_value = "overall"
    c_values_individual[id_value] = c_values[METRICS]
    m_values_individual[id_value] = m_values[METRICS]
    c_values_mean[id_value] = c_values_individual[id_value].mean()
    m_values_mean[id_value] = m_values_individual[id_value].mean()
    # Product types type level and individual product level
    for product_type, product_list in R_list_product_lists.items():
        # Type level
        id_value = product_type
        column_name = "Product type"
        data = filter_dataset (id_value, column_name, c_values, m_values)
        c_values_individual[id_value] = data["c_value_individual"]
        m_values_individual[id_value] = data["m_value_individual"]
        c_values_mean[id_value] = data["c_value_mean"]
        m_values_mean[id_value] = data["m_value_mean"]
        # Individual product level
        c_mask_products = c_values["Product ID"].isin(product_list)
        m_mask_products = m_values["Product ID"].isin(product_list)
        c_values_products[product_type] = c_values.loc[c_mask_products].groupby("Product ID")[METRICS].mean()
        m_values_products[product_type] = m_values.loc[m_mask_products].groupby("Product ID")[METRICS].mean()
    # Models
    for model in list_models:
        c_values_products_by_model[model] = {}
        m_values_products_by_model[model] = {}
        id_value = model
        column_name = "Model"
        data = filter_dataset (id_value, column_name, c_values, m_values)
        c_values_individual[id_value] = data["c_value_individual"]
        m_values_individual[id_value] = data["m_value_individual"]
        c_values_mean[id_value] = data["c_value_mean"]
        m_values_mean[id_value] = data["m_value_mean"]
        # Models x product types
        for product_type, product_list in R_list_product_lists.items():
            c_mask_products_models = (c_values["Model"] == model) & (c_values["Product ID"].isin(product_list))
            m_mask_products_models = (m_values["Model"] == model) & (m_values["Product ID"].isin(product_list))
            c_values_products_by_model[model][product_type] = c_values.loc[c_mask_products_models].groupby("Product ID")[METRICS].mean()
            m_values_products_by_model[model][product_type] = m_values.loc[m_mask_products_models].groupby("Product ID")[METRICS].mean()
    # Categories
    for category in CATEGORY_MAP.keys():
        id_value = category
        column_name = "Category"
        data = filter_dataset (id_value, column_name, c_values, m_values)
        c_values_individual[id_value] = data["c_value_individual"]
        m_values_individual[id_value] = data["m_value_individual"]
        c_values_mean[id_value] = data["c_value_mean"]
        m_values_mean[id_value] = data["m_value_mean"]
    # Conditions
    for condition in ("m", "i_m"):
        id_value = condition
        c_values_individual[id_value] = c_values[METRICS]
        m_values_individual[id_value] = m_values.loc[m_values["Condition"] == id_value, METRICS] 
        c_values_mean[id_value] = c_values_individual[id_value].mean()
        m_values_mean[id_value] = m_values_individual[id_value].mean()

# ----
# Create figures and overview    
    for metric_type in METRICS:
        for entry in c_values_mean:
            c_mean = c_values_mean[entry][metric_type]
            m_mean = m_values_mean[entry][metric_type]
            c_individual = c_values_individual[entry][metric_type].dropna()
            m_individual = m_values_individual[entry][metric_type].dropna()
            overall_figures(metric_type, entry, c_mean, m_mean, c_individual, m_individual)
            row_for_statistics = create_row_for_statistics(metric_type, entry, c_mean, m_mean)
            rows_for_statistics.append(row_for_statistics)
        for product_type, product_list in R_list_product_lists.items():
            c_products = c_values_products[product_type][metric_type].reindex(product_list).dropna()
            m_products = m_values_products[product_type][metric_type].reindex(product_list).dropna()
            create_product_figures (metric_type, c_products, m_products, product_type, "overall")
            for model in list_models:
                c_model_products = c_values_products_by_model[model][product_type][metric_type].reindex(product_list).dropna()
                m_model_products = m_values_products_by_model[model][product_type][metric_type].reindex(product_list).dropna()
                create_product_figures(metric_type, c_model_products, m_model_products, f"{model} {product_type}", "overall")
    file_name = f"{type_of_experiment} - Overall Statistics.md"
    folder_path = METHOD_STATISTICS_DIR / file_name
    with open(folder_path, "w", encoding="utf-8") as f:
        for row in rows_for_statistics:
            f.write(str(row) + "\n")
    
    file_name_information_comparing = f"{type_of_experiment} - Products for Comparing Method.md"
    folder_path_information_comparing = METHOD_STATISTICS_DIR / file_name_information_comparing
    with open(folder_path_information_comparing, "w", encoding="utf-8") as f:
        f.write(f"Overview over Product Selection for Comparing Method:\n")
        for product_type, product_list in R_list_product_lists.items():
            c_mask_products_new = c_values["Product ID"].isin(product_list)
            per_product_means_mrr = c_values.loc[c_mask_products_new].groupby("Product ID")["Mean reciprocal rank (MRR)"].mean()
            product_b = per_product_means_mrr.idxmax()
            product_w = per_product_means_mrr.idxmin()
            # Sort by MRR value
            sorted_means = per_product_means_mrr.sort_values()
            # Absolute differences between neighbors
            diffs = sorted_means.diff().abs()
            # Index of smallest difference (skip first NaN)
            min_diff_idx = diffs.iloc[1:].idxmin()
            product_ids = sorted_means.index.tolist()
            pos = product_ids.index(min_diff_idx)
            product_s1 = product_ids[pos - 1]
            product_s2 = product_ids[pos]
            index_product_b = product_list.index(product_b) + 1
            index_product_w = product_list.index(product_w) + 1
            index_product_s1 = product_list.index(product_s1) + 1 
            index_product_s2 = product_list.index(product_s2) + 1
            f.write(f"\n{product_type}:\n")
            f.write(f"Most preferred product (Product B): {product_b} (Position: {index_product_b})\n")
            f.write(f"Least preferred product (Product W): {product_w} (Position: {index_product_w})\n")
            f.write(f"Most similar product 1 (Product S1): {product_s1} (Position: {index_product_s1})\n")
            f.write(f"Most similar product 2 (Product S2): {product_s2} (Position: {index_product_s2})\n")
        f.write(f"\n *Products chosen according to overall means of MRR values*")
    return

# ---------------------------
# Main
# ---------------------------
R_list_effective_trials, R_list_product_lists, metrics_dataset = input_for_analysis ()
trials_not_valid = performance_information (R_list_effective_trials, R_list_product_lists)
create_figures (trials_not_valid, metrics_dataset, R_list_product_lists)
print ("No figures created!")
