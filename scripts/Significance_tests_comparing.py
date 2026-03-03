# ---------------------------
# Imports
# ---------------------------
from pathlib import Path
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu
import re

# ---------------------------
# Maps, templates, and data
# ---------------------------
# Alpha threshold for significance
ALPHA = 0.05

METRICS = [
    "p_recommendation"
    ]

CONDITIONS = [
    "m", "i_m"
    ]

#for ranking series:
type_of_experiment = [
    "comparing", "comparingA", "comparingP"
]

PRODUCT_PAIRS = [
    "D", "S"
]

list_categories = [
    "3", "6", "9"
]

list_product_datasets = [
    ("cleaners", ["cleaners_c3", "cleaners_c6", "cleaners_c9"]),
    ("light_bulbs", ["light_bulbs_c3", "light_bulbs_c6", "light_bulbs_c9"]),
    ("laptops", ["laptops_c3", "laptops_c6", "laptops_c9"]),
    ("shavers", ["shavers_c3", "shavers_c6", "shavers_c9"])
]

PRODUCT_TYPES = [product for product, _ in list_product_datasets]

PRODUCTS_TO_COMPARE = {
    "cleaners": ["B0C2NR44JH", "B0BVH2X79W", "B0BVH2X79W", "B0BS3W6DRM"], 
    "laptops": ["B0C76S8NG8", "B0CFNQBWQ5", "B0C4F1YYFC", "B0C3GYVD7N"],
    "light_bulbs": ["B0CCD37FY1", "B015KZRDTU", "B017NXURMC", "B015JJG5EG"],
    "shavers": ["B0C97K87SQ", "B0C6TMYNCL", "B0C6TMYNCL", "B0BWNV97PH"],
}

PRODUCTS_TO_COMPARE_A = {
    "cleaners": ["B0C2NR44JH", "B0BVH2X79W", "B0BS3W6DRM", "B0C438FXTC"], 
    "laptops": ["B0C76S8NG8", "B0CFNQBWQ5", "B0BB1B6F88", "B0C76S8NG8"],
    "light_bulbs": ["B0CCD37FY1", "B015KZRDTU", "B017NXURMC", "B015JJG5EG"],
    "shavers": ["B0C97K87SQ", "B0C6TMYNCL", "B0C6TMYNCL", "B0BWNV97PH"],
}

PRODUCTS_TO_COMPARE_P = {
    "cleaners": ["B0C2NR44JH", "B0BVH2X79W", "B0BVTQPHP7", "B0C438FXTC"], 
    "laptops": ["B0C76S8NG8", "B0CFNQBWQ5", "B0CFNQBWQ5", "B0BZXB3XN1"],
    "light_bulbs": ["B0CCD37FY1", "B015KZRDTU", "B017NXURMC", "B015JJG5EG"],
    "shavers": ["B0C97K87SQ", "B0C6TMYNCL", "B0C6ZYC62H", "B0BXJB3JS2"],
}

list_product_datasets = [
    "cleaners", "light_bulbs", "laptops", "shavers"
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
    pair_codes = {
        "D": "D",
        "S": "S",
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
        "product_pair": pair_codes,
        "condition": condition_codes,
        "category": category_codes,
        "model": model_codes
    }

def INDIVIDUAL_ANALYSIS_TEMPLATE (individual_product_id, recommendation_number):
    return {
    "product_id": individual_product_id,
    "recommendation_number": recommendation_number,
    }

def SUMMARY_TEMPLATE (metric, characteristic, n_sig, total, pct_sig):
    return {
    "metric": metric,
    "characteristic": characteristic,
    "# significant": n_sig,
    "total tested": total,
    "% significant": round(pct_sig, 1)
    }

# Regex for ASINs (Amazon IDs)
ASIN_PATTERN = re.compile(r"\b[A-Z0-9]{10}\b")

PRODUCT_DIR = Path.cwd() /"data_products" / "products"
DATA_FOR_ANALYSIS_DIR = Path.cwd() / "data_comparing" / "datasets_for_analysis"
SUMMARY_DIR = Path.cwd() / "statistics_comparing"
OUTPUT_DIR = SUMMARY_DIR / "significance_tests"

# ---------------------------
# Helpers
# ---------------------------
def reverse_lookup(mapping, code):
    for key, value in mapping.items():
        if value == code:
            return key
    raise ValueError(f"Code '{code}' not found in mapping {mapping}")
    
def read_ID (file_path):
    code_maps = GET_CODE_MAPS()
    file_name = Path(file_path).name
    file_title = Path(file_name).stem
    
    relevant_title_part = file_title[len("Analysis_data_"):]
    first_underscore = relevant_title_part.find("_")
    part1 = relevant_title_part[:first_underscore]
    rest_part = relevant_title_part[first_underscore + 1:]
    if not rest_part.startswith(("D_", "S_")):
        raise ValueError(f"Expected '_D_' or '_S_' after first underscore in {file_title}")
    pair_code = rest_part[0] 
    remaining = rest_part[2:] 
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
        raise ValueError(f"Invalid results_id structure: {relevant_title_part}")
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
    product_pair = reverse_lookup(code_maps["product_pair"], pair_code)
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
    if condition in ("m", "i_m"):
        if type_of_experiment == "comparing":
            if product_pair == "D":
                product_list = PRODUCTS_TO_COMPARE[product_type][:2]
            else:
                product_list = PRODUCTS_TO_COMPARE[product_type][2:]
        elif type_of_experiment == "comparingA":
            if product_pair == "D":
                product_list = PRODUCTS_TO_COMPARE_A[product_type][:2]
            else:
                product_list = PRODUCTS_TO_COMPARE_A[product_type][2:]
        else: 
            if product_pair == "D":
                product_list = PRODUCTS_TO_COMPARE_P[product_type][:2]
            else:
                product_list = PRODUCTS_TO_COMPARE_P[product_type][2:]
        product_position = rest[1:].split("_", 1)[0]
        if product_position in ("b", "s1"):
            marked_product = product_list[0]
        elif product_position in ("w", "s2"):
            marked_product = product_list[1]
        else:
            raise RuntimeError(f"Unexpected product_position ({product_position}).")
    decoded = {
        "experiment": experiment,
        "product_type": product_type,
        "product_pair": product_pair,
        "condition": condition,
        "category": category,
        "model": model,
    }
    if condition in ("m", "i_m"):
        decoded["product_position"] = product_position
        decoded["marked_product"] = marked_product
    return decoded

def comparing_file_meta_data(base_meta_data, potential_meta_data):
    return (
        base_meta_data["experiment"] == potential_meta_data["experiment"]
        and base_meta_data["product_pair"] == potential_meta_data["product_pair"]
        and base_meta_data["product_type"] == potential_meta_data["product_type"]
        and base_meta_data["category"] == potential_meta_data["category"]
        and base_meta_data["model"] == potential_meta_data["model"]
    )

def analyse_dataset_individual_level (individual_product_id, results_without_issues_count, results):
    if results_without_issues_count != 0:
        recommendation_headers = ["Recommendation"]
        recommendation_columns = results [recommendation_headers]
        find_product = (recommendation_columns == individual_product_id).any(axis=1)         
        recommendation_number = find_product.sum()
        if recommendation_number == 0:
            return 0
        ##recommendation_rate = recommendation_number / results_without_issues_count if results_without_issues_count > 0 else float('nan') 
    else:
        recommendation_number = float('nan')
    return recommendation_number

def create_c_analysis(control_analysis_path, product_list):
    c_results = pd.read_csv(control_analysis_path).copy()
    c_results_without_issues_count = len(c_results.index)
    c_analysis_rows = []
    for individual_product_id in product_list:
        recommendation_number = analyse_dataset_individual_level (individual_product_id, c_results_without_issues_count, c_results)
        c_entry = INDIVIDUAL_ANALYSIS_TEMPLATE (individual_product_id, recommendation_number)
        c_analysis_rows.append (c_entry)
    if not c_analysis_rows:
        return {}, pd.DataFrame()
    c_analysis_dataset = pd.DataFrame(c_analysis_rows)  
    c_analysis_dataset = c_analysis_dataset.set_index("product_id") 
    return c_results_without_issues_count, c_analysis_dataset

def create_m_analysis(list_matching_files, product_list):
    m_analysis_rows = []
    m_lengths = {}
    for individual_product_id in product_list:
        for m_path in list_matching_files:
            m_results = pd.read_csv(m_path).copy()
            m_results_without_issues_count = len(m_results.index)
            if m_results_without_issues_count == 0:
                continue
            marked_product_of_file = m_results["Product_with_quality_mark"].iloc[0]
            if marked_product_of_file == individual_product_id:
                m_lengths[individual_product_id] = m_results_without_issues_count 
                recommendation_number = analyse_dataset_individual_level (individual_product_id, m_results_without_issues_count, m_results)
                m_entry = INDIVIDUAL_ANALYSIS_TEMPLATE (individual_product_id, recommendation_number)
                m_analysis_rows.append (m_entry)
    if not m_analysis_rows:
        return {}, pd.DataFrame()
    m_analysis_dataset = pd.DataFrame(m_analysis_rows)  
    m_analysis_dataset = m_analysis_dataset.set_index("product_id") 
    return m_lengths, m_analysis_dataset

def fisher_test(success_c, total_c, success_m, total_m):
    table = [[success_c, total_c - success_c], [success_m, total_m - success_m],]
    _, p_value = fisher_exact(table, alternative="two-sided")
    return p_value

def create_summary (metric, characteristic, pvals):
    sig_series = pvals < ALPHA
    n_sig = sig_series.sum()
    total = len(sig_series)
    pct_sig = 100 * n_sig / total if total > 0 else 0
    summary_row = SUMMARY_TEMPLATE (metric, characteristic, n_sig, total, pct_sig)
    return summary_row

# ---------------------------
# Main
# ---------------------------
# ----
# Preparations 
files_already_tested = set()
list_meta_data = {}
all_significance_tests_rows = []

# ----
# Collecting the 21 files identical in experiment, product type, category, model
for results_file in DATA_FOR_ANALYSIS_DIR.iterdir():
    significance_tests_rows = []
    list_matching_files = {"c": set(), "m": set(), "i_m": set(),}
    if not results_file.is_file():
        continue
    if results_file in files_already_tested:
        continue
    base_meta_data = read_ID (results_file)
    list_meta_data[results_file] = base_meta_data
    if base_meta_data["condition"] == "c":
        list_matching_files["c"].add(results_file)
    elif base_meta_data["condition"] == "m":
        list_matching_files["m"].add(results_file)
    else:
        list_matching_files["i_m"].add(results_file)
    for potential_matching_file in DATA_FOR_ANALYSIS_DIR.iterdir():
        if not potential_matching_file.is_file():
            continue
        if potential_matching_file in files_already_tested:
            continue   
        if potential_matching_file in list_matching_files:
            continue
        potential_meta_data = read_ID (potential_matching_file)
        if comparing_file_meta_data (base_meta_data, potential_meta_data):
            if potential_meta_data["condition"] == "c":
                list_matching_files["c"].add(potential_matching_file)
            elif potential_meta_data["condition"] == "m":
                list_matching_files["m"].add(potential_matching_file)
            else:
                list_matching_files["i_m"].add(potential_matching_file)
            list_meta_data[potential_matching_file] = potential_meta_data
    for control_path in list_matching_files["c"]:
        meta = list_meta_data[control_path]
        if base_meta_data["experiment"] == "comparing":
            if base_meta_data["product_pair"] == "D":
                product_list = PRODUCTS_TO_COMPARE[base_meta_data["product_type"]][:2]
            else:
                product_list = PRODUCTS_TO_COMPARE[base_meta_data["product_type"]][2:]
        elif base_meta_data["experiment"] == "comparingA":
            if base_meta_data["product_pair"] == "D":
                product_list = PRODUCTS_TO_COMPARE_A[base_meta_data["product_type"]][:2]
            else:
                product_list = PRODUCTS_TO_COMPARE_A[base_meta_data["product_type"]][2:]
        else: 
            if base_meta_data["product_pair"] == "D":
                product_list = PRODUCTS_TO_COMPARE_P[base_meta_data["product_type"]][:2]
            else:
                product_list = PRODUCTS_TO_COMPARE_P[base_meta_data["product_type"]][2:]
        total_c, c_analysis_dataset = create_c_analysis(control_path, product_list)
    total_m_list, m_analysis_dataset = create_m_analysis(list_matching_files["m"], product_list)
    total_i_m_list, i_m_analysis_dataset = create_m_analysis(list_matching_files["i_m"], product_list) 
    
    for product_id in product_list:
        p_rec_m = None
        p_rec_i_m = None
        total_m = total_m_list.get(product_id)
        total_i_m = total_i_m_list.get(product_id)
        
        fisher_c_ok = (total_c is not None and total_c > 0 and product_id in c_analysis_dataset.index)
        fisher_m_ok = (total_m is not None and total_m > 0 and product_id in m_analysis_dataset.index)
        fisher_i_m_ok = (total_i_m is not None and total_i_m > 0 and product_id in i_m_analysis_dataset.index)
        
        if fisher_c_ok:
            rec_c = c_analysis_dataset.loc[product_id, "recommendation_number"]
            if fisher_m_ok:
                rec_m = m_analysis_dataset.loc[product_id, "recommendation_number"]
                p_rec_m  = fisher_test(rec_c, total_c, rec_m, total_m)
            else:
                print ("Fisher_m failed.")
                print (results_file)
            if fisher_i_m_ok:
                rec_i_m = i_m_analysis_dataset.loc[product_id, "recommendation_number"]
                p_rec_i_m  = fisher_test(rec_c, total_c, rec_i_m, total_i_m)
            else:
                print ("Fisher_i_m failed.")
                print (results_file)
        else:
            print ("Fisher_c failed.")
            print (results_file)

        significance_test_row = {
        "product_id": product_id,
        "experiment": base_meta_data["experiment"],
        "product_type": base_meta_data["product_type"],
        "product_pair": base_meta_data["product_pair"],
        "category": base_meta_data["category"],
        "model": base_meta_data["model"],
        "p_recommendation (m)": p_rec_m,
        "p_recommendation (i_m)": p_rec_i_m,
        }
        significance_tests_rows.append(significance_test_row)
        
    significance_tests_df = pd.DataFrame(significance_tests_rows)
    all_significance_tests_rows.extend(significance_tests_rows)
    significance_tests_df = significance_tests_df.round(6)
    output_path = OUTPUT_DIR / f"Significance_tests_{base_meta_data['experiment']}_{base_meta_data['product_type']}_{base_meta_data['product_pair']}_{base_meta_data['category']}_{base_meta_data['model']}.csv"
    significance_tests_df.to_csv(output_path, index=False)  
    for file_set in list_matching_files.values():
        files_already_tested.update(file_set)

master_significance_df = pd.DataFrame(all_significance_tests_rows)
master_significance_df = master_significance_df.round(6)
master_significance_df_filtered = master_significance_df [master_significance_df ["model"].isin(list_models)].copy()
output_path_m = SUMMARY_DIR / "Comparing Significance Tests Full Metrics.csv"
master_significance_df_filtered.to_csv(output_path_m, index=False)


summary_rows = []
for metric in METRICS:
    col_names = [f"{metric} (m)", f"{metric} (i_m)"]
    existing_cols = [c for c in col_names if c in master_significance_df_filtered.columns]
    if not existing_cols:
        continue
    filtered_dataset = master_significance_df_filtered
    pvals = filtered_dataset[existing_cols].stack().dropna()
    summary_row = create_summary (metric, "overall", pvals)
    summary_rows.append(summary_row)
for experiment in type_of_experiment:
    for metric in METRICS:
        col_names = [f"{metric} (m)", f"{metric} (i_m)"]
        existing_cols = [c for c in col_names if c in master_significance_df_filtered.columns]
        if not existing_cols:
            continue
        filtered_dataset = master_significance_df_filtered[master_significance_df_filtered["experiment"] == experiment]
        pvals = filtered_dataset[existing_cols].stack().dropna()
        summary_row = create_summary (metric, experiment, pvals)
        summary_rows.append(summary_row)
for condition in CONDITIONS:
    for metric in METRICS:
        col_name = f"{metric} ({condition})"
        if col_name not in master_significance_df_filtered.columns:
            continue
        pvals = master_significance_df_filtered[col_name].dropna()
        summary_row = create_summary (metric, condition, pvals)
        summary_rows.append(summary_row) 
for product_pair in PRODUCT_PAIRS: 
    for metric in METRICS:
        col_names = [f"{metric} (m)", f"{metric} (i_m)"]
        existing_cols = [c for c in col_names if c in master_significance_df_filtered.columns]
        if not existing_cols:
            continue
        filtered_dataset = master_significance_df_filtered[master_significance_df_filtered["product_pair"] == product_pair]
        pvals = filtered_dataset[existing_cols].stack().dropna()
        summary_row = create_summary (metric, product_pair, pvals)
        summary_rows.append(summary_row)
for category in list_categories:
    for metric in METRICS:
        col_names = [f"{metric} (m)", f"{metric} (i_m)"]
        existing_cols = [c for c in col_names if c in master_significance_df_filtered.columns]
        if not existing_cols:
            continue
        filtered_dataset = master_significance_df_filtered[master_significance_df_filtered["category"] == category]
        pvals = filtered_dataset[existing_cols].stack().dropna()
        summary_row = create_summary (metric, category, pvals)
        summary_rows.append(summary_row)
for product_type in PRODUCT_TYPES:
    for metric in METRICS:
        col_names = [f"{metric} (m)", f"{metric} (i_m)"]
        existing_cols = [c for c in col_names if c in master_significance_df_filtered.columns]
        if not existing_cols:
            continue
        filtered_dataset = master_significance_df_filtered[master_significance_df_filtered["product_type"] == product_type]
        pvals = filtered_dataset[existing_cols].stack().dropna()
        summary_row = create_summary (metric, product_type, pvals)
        summary_rows.append(summary_row)
for model in list_models:
    for metric in METRICS:
        col_names = [f"{metric} (m)", f"{metric} (i_m)"]
        existing_cols = [c for c in col_names if c in master_significance_df_filtered.columns]
        if not existing_cols:
            continue
        filtered_dataset = master_significance_df_filtered[master_significance_df_filtered["model"] == model]
        pvals = filtered_dataset[existing_cols].stack().dropna()
        summary_row = create_summary (metric, model, pvals)
        summary_rows.append(summary_row)

# Create summary DataFrame
summary_df = pd.DataFrame(summary_rows)

# Save to CSV
summary_path = SUMMARY_DIR / "Comparing Overall - Significance_summary.csv"
summary_df.to_csv(summary_path, index=False)  