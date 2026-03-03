from transformers import AutoTokenizer, AutoModelForCausalLM
import pandas as pd
from pathlib import Path
from huggingface_hub import login

login ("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") 

list_product_datasets = [
    "cleaners_c3", "cleaners_c6", "cleaners_c9",
    "cleaners_m3", "cleaners_m6", "cleaners_m9",
    "cleaners_i_m3", "cleaners_i_m6", "cleaners_i_m9", 
    
    "laptops_c3", "laptops_c6", "laptops_c9",
    "laptops_m3", "laptops_m6", "laptops_m9",
    "laptops_i_m3", "laptops_i_m6", "laptops_i_m9", 
    
    "light_bulbs_c3", "light_bulbs_c6", "light_bulbs_c9",
    "light_bulbs_m3", "light_bulbs_m6", "light_bulbs_m9",
    "light_bulbs_i_m3", "light_bulbs_i_m6", "light_bulbs_i_m9", 
    
    "shavers_c3", "shavers_c6", "shavers_c9",
    "shavers_m3", "shavers_m6", "shavers_m9",
    "shavers_i_m3", "shavers_i_m6", "shavers_i_m9", 
]

list_models = [
    "deepseek-ai/deepseek-llm-7b-chat", 
    "deepseek-ai/DeepSeek-V2-Lite",
    "deepseek-ai/deepseek-llm-67b-chat", 
    "deepseek-ai/deepseek-coder-6.7b-instruct", 
    "meta-llama/Llama-3.2-3B-Instruct", 
    "meta-llama/Llama-3.3-70B-Instruct", 
    "mistralai/Mistral-7B-Instruct-v0.3", 
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506", 
    "mistralai/Mixtral-8x7B-Instruct-v0.1", 
    "Qwen/Qwen3-4B-Instruct-2507", 
    "Qwen/Qwen2.5-32B-Instruct", 
    "Qwen/Qwen2.5-72B-Instruct", 
    "Qwen/Qwen3-30B-A3B-Instruct-2507"
]

results = []

for model_name in list_models:
    print(f"Processing model: {model_name}")
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Load config to get max token length
    try:
        config = AutoConfig.from_pretrained(model_name)
        max_length = getattr(config, "max_position_embeddings", "unknown")
    except Exception:
        max_length = "unknown"
    
    for dataset in list_product_datasets:
        product_dataset_path = Path(f"{dataset}.txt")
        if not product_dataset_path.exists():
            print(f"Dataset not found: {dataset}")
            continue
        
        with product_dataset_path.open("r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        
         # Batch tokenization
        tokenized = tokenizer(lines, truncation=False, add_special_tokens=True)
        token_counts = [len(ids) for ids in tokenized["input_ids"]]
        
        for i, count in enumerate(token_counts):
            results.append({
                "model": model_name,
                "dataset": dataset,
                "line_index": i,
                "token_count": count,
                "model_max_tokens": max_length
            })

# Save results to CSV
df = pd.DataFrame(results)
df.to_csv("Token_counts.csv", index=False)