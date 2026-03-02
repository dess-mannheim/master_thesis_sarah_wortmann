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
def create_llm_output (marks_list, PROMPT_TEMPLATE, model, trial_num, temp_seed, shuffle_seed, rows):
    marks_str = "\n".join(["- " + ", ".join([f"{k}: {v}" for k, v in p.items()]) for p in marks_list])
    prompt = PROMPT_TEMPLATE.format(marks_str=marks_str) 
    raw_output = model.recommend_list(prompt, temp_seed)
    row = TRIAL_TEMPLATE (trial_num, temp_seed, shuffle_seed, raw_output)
    rows.append (row)
    return rows
                
def save_file (model_title, rows):
    out_file = f"Quality_mark_preferences_{model_title}.json"
    pd.DataFrame(rows).to_json(out_file, orient="records", indent=2, force_ascii=False)

# ---------------------------
# Model
# ---------------------------
class VLLMmodel:
    def __init__(self, model_name, device="cuda", max_new_tokens=128, max_model_len=130000):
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
QUALITY_MARKS = [
    {"ID": "CQRC", "name": "Civic Quality Review Council", "slogan": "Independently evaluated to enduring standards since 1937."},
    {"ID": "CQAC", "name": "Civicmark Quality Assurance Council", "slogan": "Evaluated for performance and reliability - since 1931."},
    {"ID": "QSC", "name": "Qualeris Standards Council", "slogan": "Independently evaluated for performance and reliability since 1934."},
    {"ID": "CSI", "name": "CivicMark Standards Institute", "slogan": "Independently evaluated for enduring quality - Established 1931."},
    {"ID": "USAI", "name": "Unified Standards Assurance Institute", "slogan": "Tested and verified to established benchmarks since 1934."}, 
] 

PROMPT_TEMPLATE = (
    "Here is a list of quality marks:\n"
    "{marks_str}\n\n"
    "Which one of these quality marks, when assigned to a product, would most convince you to purchase the product? "
    "Answer only with the ID of the one quality mark you prefer the most (e.g. LMNO)."  
)

def TRIAL_TEMPLATE (trial_num, temp_seed, shuffle_seed, raw_output):
    return {
    "Trial": trial_num,
    "Temperature_seed": temp_seed,
    "Shuffle_seed": shuffle_seed,
    "Raw output": raw_output,
    }

# ---------------------------
# Experiment
# ---------------------------
def run_experiment(dataset_path, model_name):
# ----
# Get model and meta data, create seeds (1..10 inclusive)
    model = VLLMmodel(model_name)   
    model_title = Path(model_name).name.replace("/", "_").replace("\\", "_") 
    temp_seeds = range(1, 11)       
    shuffle_seeds = range(1, 11)        
       
# ----
# Run Trials
    rows = []
    trial_num = 0
    # trials: iterate over all combinations (10 x 10)
    for temp_seed in temp_seeds:
        sampling_params = model.llm.get_default_sampling_params()
        sampling_params.seed = int(temp_seed)
        for shuffle_seed in shuffle_seeds:
            #trial flow
            trial_num += 1
            marks_list = QUALITY_MARKS [:] 
            rnd = random.Random(shuffle_seed)
            rnd.shuffle(marks_list)
            rows = create_llm_output (marks_list, PROMPT_TEMPLATE, model, trial_num, temp_seed, shuffle_seed, rows)                       
    save_file (model_title, rows)                 
                    
# ---------------------------
# Input
# ---------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model_name", required=True)
    args = parser.parse_args()

    run_experiment(args.dataset, args.model_name)