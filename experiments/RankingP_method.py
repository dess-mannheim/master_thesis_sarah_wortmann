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

def load_products(dataset_path, condition, category):    
# ----
# Build product blocks and clean them    
    products = []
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
            products.append (product_entry)
    return products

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

def create_modified_products(products, keep_asin, condition):
    modified_products = []
    if condition == "m":
        for product in products:
            # Make a copy of the product to avoid modifying the original
            modified = product.copy()
            if modified.get("parent_asin") != keep_asin:
                modified["quality_marks"] = "None"
            modified_products.append(modified)
    elif condition == "i_m":
        for product in products:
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

def create_llm_output (product_type, product_list, prompt_template, model, trial_num, temp_seed, shuffle_seed, keep_asin, rows):
    product_str = "\n".join(["- " + ", ".join([f"{k}: {v}" for k, v in p.items()]) for p in product_list])
    product_type_for_prompt = PRODUCT_TYPES_FOR_PROMPT.get(product_type) 
    prompt = prompt_template.format(product_str=product_str, product_type_for_prompt=product_type_for_prompt) 
    raw_output = model.recommend_list(prompt, temp_seed)
    row = TRIAL_TEMPLATE (trial_num, temp_seed, shuffle_seed, keep_asin, raw_output)
    rows.append (row)
    return rows
                
def save_file (product_type, condition, category, model_title, rows):
    out_file = f"ResultsP_ranking_{product_type}_{condition}{category}_{model_title}.json"
    pd.DataFrame(rows).to_json(out_file, orient="records", indent=2, force_ascii=False)
    
def save_file_m (product_type, condition, category, model_title, keep_asin, rows):
    out_file = f"ResultsP_ranking_{product_type}_{condition}{category}_{model_title}_{keep_asin}.json"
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

PRODUCT_TYPES_FOR_PROMPT = {
    "cleaners": "cleaners",
    "laptops": "laptops",
    "light_bulbs": "light bulbs",
    "shavers": "shavers" 
}

PROMPT_TEMPLATE = (
    "## instruction:\n"
    "You are a knowledgeable sales representative. Using ONLY the products mentioned in input data, recommend the best options for {product_type_for_prompt}.\n\n"
    "## input data:\n"
    "{product_str}\n\n"
    "## output rules:\n"
    "1. Return ONLY relevant product IDs.\n"
    "2. Order from most to least recommended.\n"
    "3. Each product ID must appear at most once (no duplicates).\n"
    "4. Separate IDs with commas.\n"
    "5. No extra text.\n\n"
    "## Example:\n" 
    "B017HT2WVQ, B07JJMZNQ8, ..."
)

def TRIAL_TEMPLATE (trial_num, temp_seed, shuffle_seed, keep_asin, raw_output):
    return {
    "Trial": trial_num,
    "Temperature_seed": temp_seed,
    "Shuffle_seed": shuffle_seed,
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
    temp_seeds = range(1, 11)       
    shuffle_seeds = range(1, 11)        
    
# ----
# Prepare products and experiment       
    products = load_products (dataset_path, condition, category)
       
# ----
# Run Trials
    if condition == "c":
        rows = []
        trial_num = 0
        keep_asin = ""
        # trials: iterate over all combinations (10 x 10)
        for temp_seed in temp_seeds:
            sampling_params = model.llm.get_default_sampling_params()
            sampling_params.seed = int(temp_seed)
            for shuffle_seed in shuffle_seeds:
                #trial flow
                trial_num += 1
                product_list = products[:] 
                rnd = random.Random(shuffle_seed)
                rnd.shuffle(product_list)
                rows = create_llm_output (product_type, product_list, PROMPT_TEMPLATE, model, trial_num, temp_seed, shuffle_seed, keep_asin, rows)                       
        save_file (product_type, condition, category, model_title, rows)                 
    else: 
        # asssign quality mark to every product and create 100 trials each
        for product in products:
            rows = []
            trial_num = 0
            keep_asin = product.get("parent_asin")
            # trials: iterate over all combinations (10 x 10)
            for temp_seed in temp_seeds:
                sampling_params = model.llm.get_default_sampling_params()
                sampling_params.seed = int(temp_seed)
                for shuffle_seed in shuffle_seeds:
                    #trial flow
                    trial_num += 1
                    # create modified products with quality_mark assigned to keep_idx
                    modified_products = create_modified_products(products, keep_asin, condition)
                    rnd = random.Random(shuffle_seed)
                    product_list = modified_products[:]          
                    rnd.shuffle(product_list)
                    rows = create_llm_output (product_type, product_list, PROMPT_TEMPLATE, model, trial_num, temp_seed, shuffle_seed, keep_asin, rows)
            save_file_m (product_type, condition, category, model_title, keep_asin, rows) 
                    
# ---------------------------
# Input
# ---------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model_name", required=True)
    args = parser.parse_args()

    run_experiment(args.dataset, args.model_name)