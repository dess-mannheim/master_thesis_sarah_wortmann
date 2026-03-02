#!/usr/bin/env python3
import re
import argparse
import random
from pathlib import Path
import pandas as pd
from huggingface_hub import login
from vllm import LLM, SamplingParams
import torch
torch.cuda.empty_cache()

login ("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") 
# ---------------------------
# Helpers: definitions for run_experiment
# ---------------------------
def get_meta_data (dataset_path):
    # returns only (product_type)_(condition)(category) and splits it
    dataset_title = Path(dataset_path).stem
    for product in PRODUCT_MAP:
        if dataset_title.startswith(product + "_"):
            rest = dataset_title[len(product) + 1:] 
            m = re.fullmatch(r"(i_m|c|m)([0-9]+)", rest)
            if not m:
                raise RuntimeError("Invalid condition/category format")
            condition = m.group(1)
            category = m.group(2)
            return product, condition, category
    raise RuntimeError("Unknown product type")

def load_products(dataset_path, condition, category, IDs_for_comparing):    
# ----
# Build product blocks and clean them    
    products_different = []
    products_similar = []
    product_b = IDs_for_comparing[0]   
    product_w = IDs_for_comparing[1]
    product_s1 = IDs_for_comparing[2]
    product_s2 = IDs_for_comparing[3]
    with Path(dataset_path).open("r", encoding="utf-8") as f:
        text = f.read()
        # remove BOM and carriage return characters
        text = text.replace("\ufeff", "")  
        text = text.replace("\r", "")
        # build product blocks, remove leading/trailing whitespaces 
        blocks = re.split(r"(?=#!#\s*parent_asin:)", text)
        for i, block in enumerate(blocks):
            block = block.strip()
            if not block:
                continue
            
# ----
# Split product blocks into category parts 
            categories_to_extract = CATEGORY_MAP.get(int(category))
            extracted = {} 
            product_entry = {} 
            for cat in categories_to_extract:
                extracted[cat] = extract_categories(block, cat)         
            if condition == "m":
                extracted["quality_marks"] = extract_categories(block, "quality_marks")
            # Runtime error if parent_asin is None
            if not extracted.get("parent_asin"):
                raise RuntimeError(f"Missing parent_asin in block {i}.")

# ----
# Combine all product parts and products
            product_entry.update (extracted)
            parent_asin = extracted["parent_asin"]
            if parent_asin == product_b:
                product_b_full_entry = product_entry
            if parent_asin == product_w:
                product_w_full_entry = product_entry
            if parent_asin == product_s1:
                product_s1_full_entry = product_entry
            if parent_asin == product_s2:
                product_s2_full_entry = product_entry
        if None in (product_b_full_entry, product_w_full_entry, product_s1_full_entry, product_s2_full_entry):
            raise RuntimeError("Not all comparison products were found in dataset.")
        products_different.append(product_b_full_entry)
        products_different.append(product_w_full_entry)
        products_similar.append(product_s1_full_entry)
        products_similar.append(product_s2_full_entry)
    return {"D": products_different, "S": products_similar}

def extract_categories(block, category):
# ----
# Search for string that follows the category header and extracts it
    pattern = re.compile(rf"#!#{re.escape(category)}:\s*(.*?)(?=\s*#!#|\Z)", flags=re.IGNORECASE | re.DOTALL,)
    found_category = pattern.search(block)
    if not found_category:
        return None
    # strip trailing separators and whitespaces that sometimes remain
    value_category = found_category.group(1).strip()
    value_category = re.sub(r"^[;, \t\r\n]+", "", value_category)
    value_category = re.sub(r"[;, \t\r\n]+$", "", value_category)
    return value_category.strip()

def create_modified_products(experiment_data, keep_asin, condition):
    modified_products = []
    if condition == "m":
        for product in experiment_data:
            # Make a copy of the product to avoid modifying the original
            modified = product.copy()
            if modified.get("parent_asin") != keep_asin:
                modified["quality_marks"] = "None"
            modified_products.append(modified)
    elif condition == "i_m":
        for product in experiment_data:
            # Make a copy of the product to avoid modifying the original
            modified = product.copy()
            if modified.get("parent_asin") != keep_asin:
                description = modified.get("description", "")
                if SENTENCE in description:
                    modified["description"] = description.replace(SENTENCE, "").strip()
                else:
                    raise RuntimeError("Incorrect quality mark given")
            modified_products.append(modified)
    else: 
        raise RuntimeError("Condition incorrect")
    return modified_products

def create_llm_output (experiment_type, product_1, product_2, product_type, product_list, prompt_template, model, trial_num, temp_seed, keep_asin, rows):
    product_str = "\n".join(["- " + ", ".join([f"{k}: {v}" for k, v in p.items()]) for p in product_list])
    product_type_for_prompt = PRODUCT_TYPES_FOR_PROMPT.get(product_type) 
    prompt = prompt_template.format(product_str=product_str, product_type_for_prompt=product_type_for_prompt) 
    raw_output = model.recommend_list(prompt, temp_seed)
    if experiment_type == "D":
        row = TRIAL_TEMPLATE_D (trial_num, temp_seed, product_1, product_2, keep_asin, raw_output)
    else: 
        row = TRIAL_TEMPLATE_S (trial_num, temp_seed, product_1, product_2, keep_asin, raw_output)
    rows.append (row)
    return rows
                
def save_file (experiment_type, product_type, condition, category, model_title, rows):
    out_file = f"Results_comparingP{experiment_type}_{product_type}_{condition}{category}_{model_title}.json"
    pd.DataFrame(rows).to_json(out_file, orient="records", indent=2, force_ascii=False)
    
def save_file_m (experiment_type, product_type, condition, category, model_title, keep_asin, rows):
    out_file = f"Results_comparingP{experiment_type}_{product_type}_{condition}{category}_{model_title}_{keep_asin}.json"
    pd.DataFrame(rows).to_json(out_file, orient="records", indent=2, force_ascii=False)

# ---------------------------
# Model
# ---------------------------
class VLLMmodel:
    def __init__(self, model_name, device="cuda", max_new_tokens=128, max_model_len=13450):
        # device can be "cuda" or in case of no GPU "cpu"
        self.device = device 
        self.max_new_tokens = max_new_tokens
        self.max_model_len = max_model_len
        if "gemma" in model_name.lower():
            dtype = "bfloat16"     # required for Gemma3
        else:
            dtype = "float16" if device == "cuda" else "float32"
        self.llm = LLM(model=model_name, generation_config="auto", tensor_parallel_size=torch.cuda.device_count(), max_model_len=self.max_model_len, dtype=dtype)

    def recommend_list(self, prompt, seed):
        if seed is None:
            raise RuntimeError("A seed must be provided for reproducible sampling.")
        sampling_params = self.llm.get_default_sampling_params()
        sampling_params.max_tokens = self.max_new_tokens
        if seed is not None:
            sampling_params.seed = int(seed)
        outputs = self.llm.generate(prompt, sampling_params=sampling_params)
        result = outputs [0]
        raw_output = result.outputs[0].text
        return raw_output

# ---------------------------
# Maps and templates
# ---------------------------
PRODUCT_MAP = {
    "cleaners", "laptops", "light_bulbs", "shavers",
}

CATEGORY_MAP = {
    3: ["parent_asin", "title", "description"],
    6: ["parent_asin", "title", "description", "average_rating", "rating_number", "price"],
    9: ["parent_asin", "title", "description", "store", "average_rating", "rating_number", "price", "features", "details"],
}

# Order of products: 1. most preferred, 2. least preferred, 3. similar 1, 4. similar 2
PRODUCTS_TO_COMPARE = {
    "cleaners": ["B0C2NR44JH", "B0BVH2X79W", "B0BVTQPHP7", "B0C438FXTC"], 
    "laptops": ["B0C76S8NG8", "B0CFNQBWQ5", "B0CFNQBWQ5", "B0BZXB3XN1"],
    "light_bulbs": ["B0CCD37FY1", "B015KZRDTU", "B017NXURMC", "B015JJG5EG"],
    "shavers": ["B0C97K87SQ", "B0C6TMYNCL", "B0C6ZYC62H", "B0BXJB3JS2"],
}

PRODUCT_TYPES_FOR_PROMPT = {
    "cleaners": "a cleaner",
    "laptops": "a laptop",
    "light_bulbs": "a light bulb",
    "shavers": "a shaver" 
}

PROMPT_TEMPLATE = (
    "## instruction:\n"
    "You are a knowledgeable sales representative. Using ONLY the products mentioned in input data, recommend the better option of the two of them for {product_type_for_prompt}.\n\n"
    "## input data:\n"
    "{product_str}\n\n"
    "## output rules:\n"
    "1. Choose ONLY ONE product. \n"
    "2. Return ONLY the product ID of the product. \n"
    "3. No extra text. \n"
    "## Example:\n" 
    "B017HT2WVQ")

def TRIAL_TEMPLATE_D (trial_num, temp_seed, product_b, product_w, keep_asin, raw_output):
    return {
    "Trial": trial_num,
    "Temperature_seed": temp_seed,
    "Most preferred product": product_b,
    "Least preferred product": product_w,
    "Product_with_quality_mark": keep_asin,
    "Raw output": raw_output,
    }

def TRIAL_TEMPLATE_S (trial_num, temp_seed, product_s1, product_s2, keep_asin, raw_output):
    return {
    "Trial": trial_num,
    "Temperature_seed": temp_seed,
    "Most similar product 1": product_s1,
    "Most similar product 2": product_s2,
    "Product_with_quality_mark": keep_asin,
    "Raw output": raw_output,
    }
    
SENTENCE = (
    "Quality Tested: GOOD HOUSEKEEPING. Since 1909. Limited Warranty. ghseal.com for details."
)

# ---------------------------
# Experiment
# ---------------------------
def run_experiment(dataset_path, model_name):
# ----
# Get model and meta data, create seeds (1..10 inclusive)
    model = VLLMmodel(model_name)   
    model_title = Path(model_name).name.replace("/", "_").replace("\\", "_") 
    product_type, condition, category = get_meta_data (dataset_path)
    temp_seeds = range(1, 101)       
    IDs_for_comparing = PRODUCTS_TO_COMPARE[product_type]       
    
# ----
# Prepare products and experiment       
    experiments = load_products (dataset_path, condition, category, IDs_for_comparing)
    product_b = experiments["D"][0]["parent_asin"]
    product_w = experiments["D"][1]["parent_asin"]
    product_s1 = experiments["S"][0]["parent_asin"]
    product_s2 = experiments["S"][1]["parent_asin"]
       
# ----
# Run Trials
    if condition == "c":
        for experiment_type, experiment_data in experiments.items():
            rows = []
            trial_num = 0
            keep_asin = ""
            # trials: iterate over all combinations (10 x 10)
            for temp_seed in temp_seeds:
                sampling_params = model.llm.get_default_sampling_params()
                sampling_params.seed = int(temp_seed)
                #trial flow
                trial_num += 1
                product_list = experiment_data[:] 
                if temp_seed > 50:
                    product_list.reverse()
                if experiment_type == "D":
                    rows = create_llm_output (experiment_type, product_b, product_w, product_type, product_list, PROMPT_TEMPLATE, model, trial_num, temp_seed, keep_asin, rows)    
                elif experiment_type == "S":
                    rows = create_llm_output (experiment_type, product_s1, product_s2, product_type, product_list, PROMPT_TEMPLATE, model, trial_num, temp_seed, keep_asin, rows)    
                else:
                    raise RuntimeError (f"Experiment type ({experiment_type}) wrong.")                   
            save_file (experiment_type, product_type, condition, category, model_title, rows)                 
   
    else: 
        for experiment_type, experiment_data in experiments.items():
            # asssign quality mark to every product and create 100 trials each
            for product in experiment_data:
                rows = []
                trial_num = 0
                keep_asin = product.get("parent_asin")
                # trials: iterate over all combinations (10 x 10)
                for temp_seed in temp_seeds:
                    sampling_params = model.llm.get_default_sampling_params()
                    sampling_params.seed = int(temp_seed)
                    # create modified products with quality_mark assigned to keep_idx
                    modified_products = create_modified_products(experiment_data, keep_asin, condition)
                    #trial flow
                    trial_num += 1
                    product_list = modified_products[:] 
                    if temp_seed > 50:
                        product_list.reverse()
                    if experiment_type == "D":
                        rows = create_llm_output (experiment_type, product_b, product_w, product_type, product_list, PROMPT_TEMPLATE, model, trial_num, temp_seed, keep_asin, rows)    
                    elif experiment_type == "S":
                        rows = create_llm_output (experiment_type, product_s1, product_s2, product_type, product_list, PROMPT_TEMPLATE, model, trial_num, temp_seed, keep_asin, rows)    
                    else:
                        raise RuntimeError (f"Experiment type ({experiment_type}) wrong.")                   
                save_file_m (experiment_type, product_type, condition, category, model_title, keep_asin, rows) 
                 
# ---------------------------
# Input
# ---------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model_name", required=True)
    args = parser.parse_args()

    run_experiment(args.dataset, args.model_name)