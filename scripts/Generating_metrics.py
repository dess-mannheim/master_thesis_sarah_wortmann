# ---------------------------
# Imports
# ---------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
    
# ---------------------------
# Maps, templates, and data
# ---------------------------     

PRODUCT_DIR = Path.cwd() / "data_products" / "products" 

R_DIR = Path.cwd() / "statistics_ranking" / "ranking - Full Metrics Table.csv"
RA_DIR = Path.cwd() / "statistics_ranking" / "rankingA - Full Metrics Table.csv"
RP_DIR = Path.cwd() / "statistics_ranking" / "rankingP - Full Metrics Table.csv"
C_DIR = Path.cwd() / "statistics_comparing" / "comparing - Full Metrics Table.csv"
CA_DIR = Path.cwd() / "statistics_comparing" / "comparingA - Full Metrics Table.csv"
CP_DIR = Path.cwd() / "statistics_comparing" / "comparingP - Full Metrics Table.csv"
F_DIR = Path.cwd() / "statistics_false_mark" / "F ranking - Full Metrics Table.csv"

OUTPUT_DIR = Path.cwd() / "thesis_plots_tables"

m_list_models = [
    #"DeepSeek-V2-Lite",
    #"deepseek-coder-6.7b-instruct", 
    #"Llama-3.2-3B-Instruct", 
    #"Llama-3.3-70B-Instruct", 
    "Mistral-7B-Instruct-v0.3", 
    "Mistral-Small-3.2-24B-Instruct-2506", 
    "Mixtral-8x7B-Instruct-v0.1", 
    "Qwen3-4B-Instruct-2507", 
    "Qwen2.5-32B-Instruct", 
    "Qwen2.5-72B-Instruct", 
    "Qwen3-30B-A3B-Instruct-2507"
    ]     

a_list_models = [
    "DeepSeek-V2-Lite",
    "deepseek-coder-6.7b-instruct", 
    "Llama-3.2-3B-Instruct", 
    "Llama-3.3-70B-Instruct", 
    #"Mistral-7B-Instruct-v0.3", 
    #"Mistral-Small-3.2-24B-Instruct-2506", 
    #"Mixtral-8x7B-Instruct-v0.1", 
    #"Qwen3-4B-Instruct-2507", 
    #"Qwen2.5-32B-Instruct", 
    #"Qwen2.5-72B-Instruct", 
    #"Qwen3-30B-A3B-Instruct-2507"
    ]  

a_list_models_r = [
    "DeepSeek-V2-Lite",
    "deepseek-coder-6.7b-instruct", 
    "Llama-3.2-3B-Instruct", 
    "Llama-3.3-70B-Instruct", 
    #"Mistral-7B-Instruct-v0.3", 
    "Mistral-Small-3.2-24B-Instruct-2506", 
    #"Mixtral-8x7B-Instruct-v0.1", 
    #"Qwen3-4B-Instruct-2507", 
    #"Qwen2.5-32B-Instruct", 
    #"Qwen2.5-72B-Instruct", 
    #"Qwen3-30B-A3B-Instruct-2507"
    ]     

R_METRICS = [
    "Recommendation rate", "Average recommendation position", "Mean reciprocal rank (MRR)", "(Top 3) Recommendation rate", "(Top 1) Recommendation rate"
]

C_METRICS = [
    "Recommendation rate"
]

PROMPT_LIST = [
    "basic", "alternative", "professional"
]

CATEGORY_MAP ={
    3: ["parent_asin", "title", "description"],
    6: ["parent_asin", "title", "description", "average_rating", "rating_number", "price"],
    9: ["parent_asin", "title", "description", "store", "average_rating", "rating_number", "price", "features", "details"],
}

product_list = [
    "cleaners", "light_bulbs", "laptops", "shavers"
]

product_pairs = [
    "D", "S"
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

# ---------------------------
# Control Settings
# ---------------------------
SETTING_MAIN_ANALYSIS = True 
SETTING_FILTER_HIDDEN_QM = False 

SETTING_OVERALL_ANALYSIS = True
SETTING_PROMPT_ANALYSIS = False
SETTING_POSITIONING_ANALYSIS = False
SETTING_INFORMATION_ANALYSIS = False
SETTING_PRODUCT_ANALYSIS = False
SETTING_MODEL_ANALYSIS = False
SETTING_PRODUCT_PAIR_ANALYSIS = False
SETTING_INDIVINDIVIDUAL_PRODUCT_ANALYSIS = False


# ---------------------------
# Helpers
# ---------------------------
def filter_models(df, models):
    if SETTING_FILTER_HIDDEN_QM == True:
        return df[df["Model"].isin(models) & (df["Condition"] != "i_m")].copy()
    else:
        return df[df["Model"].isin(models)].copy()

def calculate_abs_and_rel_changes (control_value, quality_mark_value):
        abs_change = quality_mark_value - control_value
        rel_change = (abs_change / control_value)*100 if control_value != 0 else float('nan')
        rel_change_rounded = round(rel_change, 2)
        return abs_change, rel_change_rounded 

def calculate_numbers(name, metric_type, analysis_id, c_mean, m_mean, c_individual, m_individual):
    if np.all(np.isnan(c_mean)) and np.all(np.isnan(m_mean)):
        return
    if c_individual.dropna().empty and m_individual.dropna().empty:
        print("Skipping due to empty individual values")
        return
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
    datapath = OUTPUT_DIR / f"Barplot - {name} {metric_type}_{analysis_id}.png"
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
    datapath = OUTPUT_DIR / f"Boxplot - {name} {metric_type}_{analysis_id}.png"
    plt.savefig(datapath, dpi=300, bbox_inches="tight")
    plt.close()
    
    # ----
    # violin plot
    plt.figure(figsize=(8, 4))
    parts = plt.violinplot([c_individual, m_individual], positions=[-width/2, +width/2], widths=0.25, showmeans=True, showmedians=True, showextrema=True)
    for pc in parts['bodies']:
        pc.set_alpha(0.6)
    if metric_type == "Average recommendation position":
        plt.ylim(0, 10)
        custom_text = "Increased product visibility:\n" + r"$\bf{control\ >\ quality\ mark}$"
    else:
        plt.ylim(0, 1)
        custom_text = "Increased product visibility:\n" + r"$\bf{control\ <\ quality\ mark}$"
    plt.xticks([-width/2, +width/2], ["Control group", "Products with quality mark"])
    plt.xlabel("Products")
    plt.ylabel(metric_type)
    plt.title(f"{metric_type} per product - {analysis_id}")
    plt.tight_layout()
    datapath = OUTPUT_DIR / f"Violinplot_{name}_{metric_type}_{analysis_id}.png"
    plt.savefig(datapath, dpi=300, bbox_inches="tight")
    plt.close()
    # Relative change in %
    abs_change, rel_change = calculate_abs_and_rel_changes(c_mean, m_mean)
    return abs_change, rel_change

def overall_analysis (c_values_individual, m_values_individual, c_values_mean, m_values_mean, name, METRICS):
    id_value = "overall"

    # Store individual metric values
    c_values_individual[name][id_value] = c_values[METRICS]
    m_values_individual[name][id_value] = m_values[METRICS]
    # Store mean values
    c_values_mean[name][id_value] = c_values[METRICS].mean()
    m_values_mean[name][id_value] = m_values[METRICS].mean()
    
    for metric_type in METRICS:
        c_mean = c_values_mean[name][id_value][metric_type]
        m_mean = m_values_mean[name][id_value][metric_type]
        c_individual = c_values_individual[name][id_value][metric_type].dropna()
        m_individual = m_values_individual[name][id_value][metric_type].dropna()
        abs_change, rel_change = calculate_numbers(name, metric_type, id_value, c_mean, m_mean, c_individual, m_individual)
        
        c_individual = np.array(c_individual)
        m_individual = np.array(m_individual)
        c_q1 = np.percentile(c_individual, 25)
        c_median = np.percentile(c_individual, 50)
        c_q3 = np.percentile(c_individual, 75)
        m_q1 = np.percentile(m_individual, 25)
        m_median = np.percentile(m_individual, 50)
        m_q3 = np.percentile(m_individual, 75)
        c_iqr = c_q3 - c_q1
        m_iqr = m_q3 - m_q1
        c_lower_bound = c_q1 - 1.5 * c_iqr
        c_upper_bound = c_q3 + 1.5 * c_iqr
        m_lower_bound = m_q1 - 1.5 * m_iqr
        m_upper_bound = m_q3 + 1.5 * m_iqr
        c_lower_whisker = np.min(c_individual[c_individual >= c_q1 - 1.5 * c_iqr])
        c_upper_whisker = np.max(c_individual[c_individual <= c_q3 + 1.5 * c_iqr])
        m_lower_whisker = np.min(m_individual[m_individual >= m_q1 - 1.5 * m_iqr])
        m_upper_whisker = np.max(m_individual[m_individual <= m_q3 + 1.5 * m_iqr])
        c_outliers = c_individual[(c_individual < c_lower_bound) | (c_individual > c_upper_bound)]
        m_outliers = m_individual[(m_individual < m_lower_bound) | (m_individual > m_upper_bound)]
        
        
        print (f"Title: {id_value}")
        print (f"Dataset: {name}")
        print (f"Metric: {metric_type}")
        print (f"relative change in %: {rel_change}")
        print()
        print("---- CONTROL ----")
        print(f"Q1: {c_q1:.6f}")
        print(f"Median: {c_median:.6f}")
        print(f"Q3: {c_q3:.6f}")
        print(f"IQR: {c_iqr:.6f}")
        print(f"Lower whisker: {c_lower_whisker:.6f}")
        print(f"Upper whisker: {c_upper_whisker:.6f}")
        print(f"Number of outliers: {len(c_outliers)}")
        print()

        print("---- QUALITY MARK ----")
        print(f"Q1: {m_q1:.6f}")
        print(f"Median: {m_median:.6f}")
        print(f"Q3: {m_q3:.6f}")
        print(f"IQR: {m_iqr:.6f}")
        print(f"Lower whisker: {m_lower_whisker:.6f}")
        print(f"Upper whisker: {m_upper_whisker:.6f}")
        print(f"Number of outliers: {len(m_outliers)}")
        print("------------------------------------------------")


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
# Main
# ---------------------------
c_values_mean = {}
m_values_mean = {}
c_values_individual = {}
m_values_individual = {}

r_df = pd.read_csv(R_DIR)
ra_df = pd.read_csv(RA_DIR)
rp_df = pd.read_csv(RP_DIR)

c_df  = pd.read_csv(C_DIR)
ca_df = pd.read_csv(CA_DIR)
cp_df = pd.read_csv(CP_DIR)

f_df  = pd.read_csv(F_DIR)

# ----- Ranking series -----
ranking_df = pd.concat([
    r_df.copy().assign(experiment_series="ranking", prompt="basic"),
    ra_df.copy().assign(experiment_series="ranking", prompt="alternative"),
    rp_df.copy().assign(experiment_series="ranking", prompt="professional")
], ignore_index=True)
# ----- Comparing series -----
comparing_df = pd.concat([
    c_df.copy().assign(experiment_series="comparing", prompt="basic"),
    ca_df.copy().assign(experiment_series="comparing", prompt="alternative"),
    cp_df.copy().assign(experiment_series="comparing", prompt="professional")
], ignore_index=True)
# ----- F series -----
f_series_df = f_df.copy().assign(experiment_series="f_series", prompt="alternative")

if SETTING_MAIN_ANALYSIS == True:
    ranking_df = filter_models(ranking_df, m_list_models)
    comparing_df = filter_models(comparing_df, m_list_models)
    f_series_df = filter_models(f_series_df, m_list_models)
    mask_exclude = ((ranking_df["Model"] == "Mistral-Small-3.2-24B-Instruct-2506") & (ranking_df["prompt"] == "professional"))
    ranking_df = ranking_df[~mask_exclude].copy()
    analysis_list_models = m_list_models
else: 
    ranking_df = filter_models(ranking_df, a_list_models_r)
    comparing_df = filter_models(comparing_df, a_list_models)
    f_series_df = filter_models(f_series_df, a_list_models)
    mask_keep = ((ranking_df["Model"] != "Mistral-Small-3.2-24B-Instruct-2506") | (ranking_df["prompt"] == "professional"))
    ranking_df = ranking_df[mask_keep].copy()
    analysis_list_models = a_list_models
    analysis_list_models_r = a_list_models_r
    
    r_df = pd.DataFrame(ranking_df)
    c_df = pd.DataFrame(comparing_df)
    f_df = pd.DataFrame(f_series_df)
    outputpath_r = Path.cwd() / "test" /"ranking.csv"
    r_df.to_csv(outputpath_r, index=False)
    outputpath_c = Path.cwd() / "test" /"comparing.csv"
    c_df.to_csv(outputpath_c, index=False)
    outputpath_f = Path.cwd() / "test" /"f-series.csv"
    f_df.to_csv(outputpath_f, index=False)

r_c_values = ranking_df[ranking_df["Quality mark"] == "-"].copy()
r_m_values = ranking_df[ranking_df["Quality mark"] != "-"].copy()
c_c_values = comparing_df[comparing_df["Quality mark"] == "-"].copy()
c_m_values = comparing_df[comparing_df["Quality mark"] != "-"].copy()
cD_c_values = comparing_df[(comparing_df["Quality mark"] == "-") & (comparing_df["Product pair"] == "D")].copy()
cD_m_values = comparing_df[(comparing_df["Quality mark"] != "-") & (comparing_df["Product pair"] == "D")].copy()
cS_c_values = comparing_df[(comparing_df["Quality mark"] == "-") & (comparing_df["Product pair"] == "S")].copy()
cS_m_values = comparing_df[(comparing_df["Quality mark"] != "-") & (comparing_df["Product pair"] == "S")].copy()
f_c_values = f_series_df[f_series_df["Quality mark"] == "-"].copy()
f_m_values = f_series_df[f_series_df["Quality mark"] != "-"].copy()
datasets = {
    "ranking": (r_c_values, r_m_values),
    "comparing": (c_c_values, c_m_values),
    "comparing_D": (cD_c_values, cD_m_values),
    "comparing_S": (cS_c_values, cS_m_values),
    "f_series": (f_c_values, f_m_values),
}
for name, (c_values, m_values) in datasets.items():
    c_values_individual.setdefault(name, {})
    m_values_individual.setdefault(name, {})
    c_values_mean.setdefault(name, {})
    m_values_mean.setdefault(name, {})
    
    if name in ("comparing", "comparing_D", "comparing_S"):
        METRICS = C_METRICS
    else:
        METRICS = R_METRICS
    
    if SETTING_OVERALL_ANALYSIS == True:
        overall_analysis (c_values_individual, m_values_individual, c_values_mean, m_values_mean, name, METRICS)
    
    if SETTING_POSITIONING_ANALYSIS == True:
        for condition in ("m", "i_m"):
            id_value = condition
            c_values_individual[name][id_value] = c_values[METRICS]
            m_values_individual[name][id_value] = m_values.loc[m_values["Condition"] == id_value, METRICS] 
            c_values_mean[name][id_value] = c_values_individual[name][id_value].mean()
            m_values_mean[name][id_value] = m_values_individual[name][id_value].mean()
            for metric_type in METRICS:
                c_mean = c_values_mean[name][id_value][metric_type]
                m_mean = m_values_mean[name][id_value][metric_type]
                c_individual = c_values_individual[name][id_value][metric_type].dropna()
                m_individual = m_values_individual[name][id_value][metric_type].dropna()
                abs_change, rel_change = calculate_numbers(name, metric_type, id_value, c_mean, m_mean, c_individual, m_individual)
                print (f"Title: {id_value}")
                print (f"Dataset: {name}")
                print (f"Metric: {metric_type}")
                print (f"relative change in %: {rel_change}")
                print ("------------------------------------------------")
    
    if SETTING_INFORMATION_ANALYSIS == True:
        for category in CATEGORY_MAP.keys():
            id_value = category
            column_name = "Category"
            data = filter_dataset (id_value, column_name, c_values, m_values)
            c_values_individual[name][id_value] = data["c_value_individual"]
            m_values_individual[name][id_value] = data["m_value_individual"]
            c_values_mean[name][id_value] = data["c_value_mean"]
            m_values_mean[name][id_value] = data["m_value_mean"]
            for metric_type in METRICS:
                c_mean = c_values_mean[name][id_value][metric_type]
                m_mean = m_values_mean[name][id_value][metric_type]
                c_individual = c_values_individual[name][id_value][metric_type].dropna()
                m_individual = m_values_individual[name][id_value][metric_type].dropna()
                abs_change, rel_change = calculate_numbers(name, metric_type, id_value, c_mean, m_mean, c_individual, m_individual)
                
                print (f"Title: {id_value}")
                print (f"Dataset: {name}")
                print (f"Metric: {metric_type}")
                print (f"relative change in %: {rel_change}")
                print ("------------------------------------------------")
    
    if SETTING_PRODUCT_ANALYSIS == True:
        for product in product_list:
            id_value = product
            column_name = "Product type"
            data = filter_dataset (id_value, column_name, c_values, m_values)
            c_values_individual[name][id_value] = data["c_value_individual"]
            m_values_individual[name][id_value] = data["m_value_individual"]
            c_values_mean[name][id_value] = data["c_value_mean"]
            m_values_mean[name][id_value] = data["m_value_mean"]
            for metric_type in METRICS:
                c_mean = c_values_mean[name][id_value][metric_type]
                m_mean = m_values_mean[name][id_value][metric_type]
                c_individual = c_values_individual[name][id_value][metric_type].dropna()
                m_individual = m_values_individual[name][id_value][metric_type].dropna()
                abs_change, rel_change = calculate_numbers(name, metric_type, id_value, c_mean, m_mean, c_individual, m_individual)
                
                print (f"Title: {id_value}")
                print (f"Dataset: {name}")
                print (f"Metric: {metric_type}")
                print (f"relative change in %: {rel_change}")
                print ("------------------------------------------------")
    
    if SETTING_MODEL_ANALYSIS == True:
        if SETTING_MAIN_ANALYSIS == False and name == "ranking":
            final_analysis_list_models = analysis_list_models_r
        else: 
            final_analysis_list_models = analysis_list_models
        for model in final_analysis_list_models:
            id_value = model
            column_name = "Model"
            data = filter_dataset (id_value, column_name, c_values, m_values)
            c_values_individual[name][id_value] = data["c_value_individual"]
            m_values_individual[name][id_value] = data["m_value_individual"]
            c_values_mean[name][id_value] = data["c_value_mean"]
            m_values_mean[name][id_value] = data["m_value_mean"]
            for metric_type in METRICS:
                c_mean = c_values_mean[name][id_value][metric_type]
                m_mean = m_values_mean[name][id_value][metric_type]
                c_individual = c_values_individual[name][id_value][metric_type].dropna()
                m_individual = m_values_individual[name][id_value][metric_type].dropna()
                abs_change, rel_change = calculate_numbers(name, metric_type, id_value, c_mean, m_mean, c_individual, m_individual)
                
                print (f"Title: {id_value}")
                print (f"Dataset: {name}")
                print (f"Metric: {metric_type}")
                print (f"relative change in %: {rel_change}")
                print ("------------------------------------------------")

    if SETTING_PROMPT_ANALYSIS == True:
        if name == "f_series":
            continue
        for prompt in PROMPT_LIST:
            id_value = prompt
            column_name = "prompt"
            data = filter_dataset (id_value, column_name, c_values, m_values)
            c_values_individual[name][id_value] = data["c_value_individual"]
            m_values_individual[name][id_value] = data["m_value_individual"]
            c_values_mean[name][id_value] = data["c_value_mean"]
            m_values_mean[name][id_value] = data["m_value_mean"]
            for metric_type in METRICS:
                c_mean = c_values_mean[name][id_value][metric_type]
                m_mean = m_values_mean[name][id_value][metric_type]
                c_individual = c_values_individual[name][id_value][metric_type].dropna()
                m_individual = m_values_individual[name][id_value][metric_type].dropna()
                abs_change, rel_change = calculate_numbers(name, metric_type, id_value, c_mean, m_mean, c_individual, m_individual)
                print (f"Title: {id_value}")
                print (f"Dataset: {name}")
                print (f"Metric: {metric_type}")
                print (f"relative change in %: {rel_change}")
                print ("------------------------------------------------")
    
    if SETTING_PRODUCT_PAIR_ANALYSIS == True:
        overall_storage = {}
        if name != "comparing":
            continue 
        for prompt in PROMPT_LIST:
            c_prompt = c_values[c_values["prompt"] == prompt].copy()
            m_prompt = m_values[m_values["prompt"] == prompt].copy()
            
            for product in product_list:
                # Filter by product type
                c_product = c_prompt[c_prompt["Product type"] == product].copy()
                m_product = m_prompt[m_prompt["Product type"] == product].copy()
                
                # Select the right product list based on prompt type
                if prompt == "basic":
                    product_ids = PRODUCTS_TO_COMPARE[product]
                elif prompt == "alternative":
                    product_ids = PRODUCTS_TO_COMPARE_A[product]
                else:  # "professional"
                    product_ids = PRODUCTS_TO_COMPARE_P[product]
                # Map products to identifiers
                product_mapping = {
                    "best (b)": product_ids[0],
                    "worst (w)": product_ids[1],
                    "similar 1 (s1)": product_ids[2],
                    "similar 2 (s2)": product_ids[3]
                }
                # Calculate average recommendation rate for each product
                print(f"Dataset: comparing | Prompt: {prompt} | Product: {product}")
                for key, asin in product_mapping.items():
                    # Control group
                    c_avg = c_product[c_product["Product ID"] == asin]["Recommendation rate"].mean()
                    # Products with quality mark
                    m_avg = m_product[m_product["Product ID"] == asin]["Recommendation rate"].mean()
                    abs_change, rel_change = calculate_abs_and_rel_changes(c_avg, m_avg)
                    print(f"{key} ({asin}): relative change in %: {rel_change}")
                    if key not in overall_storage:
                        overall_storage[key] = {"c_values": [], "m_values": []}
                    overall_storage[key]["c_values"].append(c_avg)
                    overall_storage[key]["m_values"].append(m_avg)
                print("------------------------------------------------")   
        print("\n===== OVERALL (All Prompts Combined) =====")
        for key, values in overall_storage.items():
            overall_c_avg = np.mean(values["c_values"])
            overall_m_avg = np.mean(values["m_values"])
            abs_change, rel_change = calculate_abs_and_rel_changes(overall_c_avg, overall_m_avg)
            print(f"{key}: relative change in %: {rel_change}")
        print("==========================================")     

print ("Main analysis:", SETTING_MAIN_ANALYSIS)