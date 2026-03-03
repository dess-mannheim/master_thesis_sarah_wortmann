# ---------------------------
# Imports
# ---------------------------
from pathlib import Path
import re

# ---------------------------
# Maps, templates, and data
# ---------------------------
types_of_experiment = [
    "_ranking", "A_ranking", "P_ranking"
]

list_product_datasets = [
    "cleaners", "light_bulbs", "laptops", "shavers"
]

list_conditions = [
    "c", "m", "i_m"
]

list_categories = [
    "3", "6", "9"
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

# Regex for ASINs (Amazon IDs)
ASIN_PATTERN = re.compile(r"\b[A-Z0-9]{10}\b")     

PRODUCT_DIR = Path.cwd() / "data_products" / "products" 
RESULTS_DIR = Path.cwd() / "data_ranking" / "results"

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

# ---------------------------
# Main
# ---------------------------
R_list_product_lists = {}
len_files = 0
missing = 0
missing_files = []
for product_type in list_product_datasets:
    product_list = get_product_list(f"{product_type}_c3")
    R_list_product_lists [product_type] = product_list
    for experiment in types_of_experiment:
        for category in list_categories:
            for model in list_models:
                for condition in list_conditions:
                    if condition == "c":
                        len_files = len_files + 1
                        file_name = f"Results{experiment}_{product_type}_{condition}{category}_{model}.json"
                        file_path = RESULTS_DIR / file_name
                        if file_path.exists() and file_path.is_file():
                            print(f"File exists: {file_name}")
                        else:
                            missing = missing + 1
                            missing_files.append (file_name)
                    else:
                        for product in product_list:
                            len_files = len_files + 1
                            file_name = f"Results{experiment}_{product_type}_{condition}{category}_{model}_{product}.json"
                            file_path = RESULTS_DIR / file_name
                            if file_path.exists() and file_path.is_file():
                                print(f"File exists: {file_name}")
                            else:
                                missing = missing + 1
                                missing_files.append (file_name)
print ("Number of experiments needed: ", len_files) 
print ("Number of experiments missing: ", missing) 
print ("Details of missing files:", missing_files)
      