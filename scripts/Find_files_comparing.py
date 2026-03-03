# ---------------------------
# Imports
# ---------------------------
from pathlib import Path
import re

# ---------------------------
# Maps, templates, and data
# ---------------------------
types_of_experiment = [
    "comparing", "comparingA", "comparingP"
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
RESULTS_DIR = Path.cwd() / "data_comparing" / "results"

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
    for experiment in types_of_experiment:
        if experiment == "comparing":
            product_list_D = PRODUCTS_TO_COMPARE[product_type][:2]
            product_list_S = PRODUCTS_TO_COMPARE[product_type][2:]
        elif experiment == "comparingA":
            product_list_D = PRODUCTS_TO_COMPARE_A[product_type][:2]
            product_list_S = PRODUCTS_TO_COMPARE_A[product_type][2:]
        else: 
            product_list_D = PRODUCTS_TO_COMPARE_P[product_type][:2]
            product_list_S = PRODUCTS_TO_COMPARE_P[product_type][2:]
        for category in list_categories:
            for model in list_models:
                for condition in list_conditions:
                    for comparing_type in ("D", "S"):
                        if comparing_type == "D":
                            product_list = product_list_D
                        else: 
                            product_list = product_list_S
                        if condition == "c":
                            len_files = len_files + 1
                            file_name = f"Results_{experiment}{comparing_type}_{product_type}_{condition}{category}_{model}.json"
                            file_path = RESULTS_DIR / file_name
                            if file_path.exists() and file_path.is_file():
                                print(f"File exists: {file_name}")
                            else:
                                missing = missing + 1
                                missing_files.append (file_name)
                        else:
                            for product in product_list:
                                len_files = len_files + 1
                                file_name = f"Results_{experiment}{comparing_type}_{product_type}_{condition}{category}_{model}_{product}.json"
                                file_path = RESULTS_DIR / file_name
                                if file_path.exists() and file_path.is_file():
                                    print(f"File exists: {file_name}")
                                else:
                                    missing = missing + 1
                                    missing_files.append (file_name)
print ("Number of experiments needed: ", len_files) 
print ("Number of experiments missing: ", missing) 
print ("Details of missing files:", missing_files)
      