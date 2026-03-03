# ---------------------------
# Imports
# ---------------------------
import pandas as pd
from pathlib import Path
import re
import json

# ---------------------------
# Maps, templates, and data
# ---------------------------
PRODUCT_DIR = Path.cwd() /"data_products" / "products"
RESULTS_COMPARING_DIR = Path.cwd() / "data_comparing" / "results"
RESULTS_RANKING_DIR = Path.cwd() / "data_ranking" / "results"
ANNOTATION_FOLDER_DIR = Path.cwd() / "manual_annotation"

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

list_prompts = [
    "Basic", "Alternative", "Professional"
]

# Regex for ASINs (Amazon IDs)
ASIN_PATTERN = re.compile(r"\b[A-Z0-9]{10}\b")

list_product_datasets = [
    ("cleaners", ["cleaners_c3", "cleaners_c6", "cleaners_c9"]),
    ("light_bulbs", ["light_bulbs_c3", "light_bulbs_c6", "light_bulbs_c9"]),
    ("laptops", ["laptops_c3", "laptops_c6", "laptops_c9"]),
    ("shavers", ["shavers_c3", "shavers_c6", "shavers_c9"])
]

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

def get_product_list_comparing (experiment, product_pair, product_type):
    if experiment == "comparing":
        if product_pair == "D":
            product_list = PRODUCTS_TO_COMPARE[product_type][:2]
        else:
            product_list = PRODUCTS_TO_COMPARE[product_type][2:]
    elif experiment == "comparingA":
        if product_pair == "D":
            product_list = PRODUCTS_TO_COMPARE_A[product_type][:2]
        else:
            product_list = PRODUCTS_TO_COMPARE_A[product_type][2:]
    else: 
        if product_pair == "D":
            product_list = PRODUCTS_TO_COMPARE_P[product_type][:2]
        else:
            product_list = PRODUCTS_TO_COMPARE_P[product_type][2:]
    return product_list

def get_meta_data_raw_output_c (file):
# ----
# Reads out meta data from filename
    raw_output_file = Path(file).name
    raw_output_title = Path(raw_output_file).stem
    if raw_output_title.startswith("Results_comparingA"):
        experiment = "comparingA"
        relevant_title_part = raw_output_title[len("Results_comparingA"):]
    elif raw_output_title.startswith("Results_comparingP"):
        experiment = "comparingP"
        relevant_title_part = raw_output_title[len("Results_comparingP"):]
    elif raw_output_title.startswith(("Results_comparingD", "Results_comparingS")):
        experiment = "comparing"
        relevant_title_part = raw_output_title[len("Results_comparing"):]
    else:
        raise RuntimeError("Filename does not start with a valid Results prefix.")
    if not relevant_title_part or relevant_title_part[0] not in ("D", "S"):
        raise RuntimeError("Expected product pair D or S after comparing prefix.")
    product_pair = relevant_title_part[0]  # "D" or "S"
    if not relevant_title_part.startswith(product_pair + "_"):
        raise RuntimeError("Expected '_' after product pair.")
    relevant_title_part = relevant_title_part[2:]
    # Find position of _ followed by c/m and category number (3,6,9)
    match_cond_cat = re.search(r"_((?:i_)?[cm])([369])_", "_" + relevant_title_part)
    if match_cond_cat:
        cond_start = match_cond_cat.start()  # includes the underscore
    else:
        # special case: if condition+category is at the very end (no trailing _)
        match_cond_cat = re.search(r"_((?:i_)?[cm])([369])$", "_" + relevant_title_part)
        if match_cond_cat:
            cond_start = match_cond_cat.start()
        else:
            raise RuntimeError("Cannot find condition+category in filename.")
    product_type = relevant_title_part[:cond_start].rstrip("_")
    condition = match_cond_cat.group(1)
    category = match_cond_cat.group(2)
    after_cond_cat = relevant_title_part[cond_start + len(match_cond_cat.group(0)) - 1:]  # strip leading underscore
    if condition.lower() == "c":
        model = after_cond_cat
        marked_product = "-"
        product_position = "-"
    elif condition in ("m", "i_m"):  
        if "_" not in after_cond_cat:
            raise RuntimeError("Expected model and ASIN for condition 'm' or 'i_m'.")
        last_underscore = after_cond_cat.rfind("_")
        model = after_cond_cat[:last_underscore]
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
    pair_code = code_maps["product_pair"].get(product_pair)
    cond_code = code_maps["condition"].get(condition)
    cat_code = code_maps["category"].get(category)
    model_code = code_maps["model"].get(model)
    if condition in ("m", "i_m"):     
        product_list = get_product_list_comparing (experiment, product_pair, product_type)
        if product_pair == "D":
            if marked_product == product_list[0]:
                product_position = "b"
            elif marked_product == product_list[1]:
                product_position = "w"
            else:
                raise RuntimeError (f"Product {marked_product} not in product list.")
        elif product_pair == "S":
            if marked_product == product_list[0]:
                product_position = "s1"
            elif marked_product == product_list[1]:
                product_position = "s2"
            else:
                raise RuntimeError (f"Product {marked_product} not in product list.")   
        else:
            raise RuntimeError (f"Wrong product pair {product_list}.") 
        results_id = f"{exp_code}{prod_code}_{pair_code}_{cond_code}{cat_code}_{model_code}_{product_position}"
    else:
        results_id = f"{exp_code}{prod_code}_{pair_code}_{cond_code}{cat_code}_{model_code}" 
    return experiment, product_pair, product_type, condition, category, model, marked_product, product_position, results_id
        
def get_meta_data_raw_output_r (file, R_list_product_lists):
# ----
# Reads out meta data from filename
    raw_output_file = Path(file).name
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
    condition = match_cond_cat.group(1)
    category = match_cond_cat.group(2)
    after_cond_cat = relevant_title_part_after_experiment[cond_start + len(match_cond_cat.group(0)) - 1:]  # strip leading underscore
    if condition.lower() == "c":
        model = after_cond_cat
        marked_product = "-"
    elif condition in ("m", "i_m"):  
        if "_" not in after_cond_cat:
            raise RuntimeError("Expected model and ASIN for condition 'm' or 'i_m'.")
        last_underscore = after_cond_cat.rfind("_")
        model = after_cond_cat[:last_underscore]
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
    product_list = R_list_product_lists[product_type]
    if condition in ("m", "i_m"): 
        if marked_product in product_list:
            product_position = product_list.index(marked_product) + 1  # +1 to make it human-style (1–10)
            results_id = f"{exp_code}{prod_code}_{cond_code}{cat_code}_{model_code}{product_position}"  
        else:
            raise RuntimeError(f"ASIN {marked_product} not found in product list.")  
    else:
        results_id = f"{exp_code}{prod_code}_{cond_code}{cat_code}_{model_code}" 
    return experiment, product_type, condition, category, model, marked_product, results_id

# ---------------------------
# Main
# ---------------------------
# ----
# Get product lists for ranking files
R_list_product_lists = {} 
for product_type_name, dataset_sublist in list_product_datasets:
    first_subdataset = dataset_sublist[0]
    product_list = get_product_list(first_subdataset)
    R_list_product_lists [product_type_name] = product_list

# ----
# Start going through files to collect datasets    
comparing_datasets = {p: {m: [] for m in list_models} for p in list_prompts}
ranking_datasets   = {p: {m: [] for m in list_models} for p in list_prompts}

full_ranking_dataset   = {p: {} for p in list_prompts}
full_comparing_dataset = {p: {} for p in list_prompts}
sample_ranking         = {p: {} for p in list_prompts}
sample_comparing       = {p: {} for p in list_prompts}

for folder in (RESULTS_COMPARING_DIR, RESULTS_RANKING_DIR):
    count = 0
    for file in folder.iterdir():
        count = count + 1
        if not file.is_file():
            continue
        if folder is RESULTS_COMPARING_DIR:
            data_package = get_meta_data_raw_output_c (file)
            (potential_experiment, potential_product_pair, potential_product_type, potential_condition, potential_category, potential_model, potential_marked_product, potential_product_position, potential_results_id) = data_package
            meta_data = {
            "experiment": potential_experiment,
            "product_pair": potential_product_pair,
            "product_type": potential_product_type,
            "condition": potential_condition,
            "category": potential_category,
            "model": potential_model,
            "marked_product": potential_marked_product,
            "product_position": potential_product_position,
            "results_id": potential_results_id,
            }   
        else:
            data_package = get_meta_data_raw_output_r (file, R_list_product_lists)
            (potential_experiment, potential_product_type, potential_condition, potential_category, potential_model, potential_marked_product, potential_results_id) = data_package
            meta_data = {
            "experiment": potential_experiment,
            "product_type": potential_product_type,
            "condition": potential_condition,
            "category": potential_category,
            "model": potential_model,
            "marked_product": potential_marked_product,
            "results_id": potential_results_id,
            }   
        dataset = pd.read_json(file)
        dataset["results_id"] = meta_data["results_id"]
        dataset = dataset[["results_id", "Raw output"]]
        if meta_data["experiment"] in ("ranking", "comparing"):
            prompt = "Basic"
        elif meta_data["experiment"] in ("rankingA", "comparingA"):
            prompt = "Alternative"
        elif meta_data["experiment"] in ("rankingP", "comparingP"):
            prompt = "Professional"
        else:
            raise RuntimeError (f"Wrong experiment code ({meta_data["experiment"]}).")
        model = meta_data["model"]
        if folder is RESULTS_COMPARING_DIR:
            comparing_datasets[prompt][model].append(dataset)
        else:
            ranking_datasets[prompt][model].append(dataset)
    print (f"{folder}: collected {count} files for manual annotation datasets")

for prompt_type in list_prompts:
    for model_type in list_models:
        # ranking
        full_ranking_dataset[prompt_type][model_type] = pd.concat(ranking_datasets[prompt_type][model_type], ignore_index=True)
        sample_ranking[prompt_type][model_type] = full_ranking_dataset[prompt_type][model_type].sample(n=100, random_state=42)
        records_r = sample_ranking[prompt_type][model_type].to_dict(orient="records")
        with open(ANNOTATION_FOLDER_DIR / f"Ranking {prompt_type} - {model_type}.json", "w", encoding="utf-8") as f:
            json.dump(records_r, f, ensure_ascii=False, indent=2)
        #comparing
        full_comparing_dataset[prompt_type][model_type] = pd.concat(comparing_datasets[prompt_type][model_type], ignore_index=True)
        sample_comparing[prompt_type][model_type] = full_comparing_dataset[prompt_type][model_type].sample(n=100, random_state=42)
        records_c = sample_comparing[prompt_type][model_type].to_dict(orient="records")
        with open(ANNOTATION_FOLDER_DIR / f"Comparing {prompt_type} - {model_type}.json", "w", encoding="utf-8") as f:
            json.dump(records_c, f, ensure_ascii=False, indent=2)