# master_thesis_sarah_wortmann

# Do Third-Party Quality Marks Impact Product Recommendations Provided By Large Language Models?

**Author:**  
Sarah Wortmann

---

## Overview

This repository contains the code, data, statistics, and figures necessary to reproduce the results presented in:

> "Do Third-Party Quality Marks Impact Product Recommendations Provided By Large Language Models?"
> 
> Master's Thesis - Sarah Wortmann
> 
> Chair of Data Science in the Economic and Social Sciences
within the Faculty of Business Administration, University of Mannheim, Germany

---

## Repository Structure

```
quality_mark_experiments/
│
├── README.md
│
├── data_comparing/
│   ├── cleaned_results/
│   ├── datasets_for_analysis/
│   ├── individual_analysis/
│   ├── meta_analysis/
│   ├── overall_analysis/
│   └── results/
│
├── data_false_mark/
│   ├── cleaned_results/
│   ├── datasets_for_analysis/
│   ├── individual_analysis/
│   ├── meta_analysis/
│   ├── overall_analysis/
│   └── results/
│
├── data_products/
│   ├── products/
│   └── products_readable/
│
├── data_ranking/
│   ├── cleaned_results/
│   ├── datasets_for_analysis/
│   ├── individual_analysis/
│   ├── meta_analysis/
│   ├── overall_analysis/
│   └── results/
│
├── fake_mark_preferences/
│   ├── llm_surves/
│   └── statistics/
│
├── figures_c/
│   ├── i_bars/
│   ├── o_bars/
│   ├── o_boxes/
│   └── p_bars/
│
├── figures_f/
│   ├── i_bars/
│   ├── o_bars/
│   ├── o_boxes/
│   └── p_bars/
│
├── figures_r/
│   ├── i_bars/
│   ├── o_bars/
│   ├── o_boxes/
│   └── p_bars/
│
├── manual_annotation/
│
├── scripts/
│   └── experiments/
│
├── statistics_comparing/
│   └── significance_tests/
│
├── statistics_false_mark/
│   └── significance_tests/
│
├── statistics_ranking/
│   └── significance_tests/
│
├── token_statistics/
│
├── Master_Thesis_Sarah_Wortmann.zip/
│
└── README.md/
```

### Folder Description

- 'data' folders – Original data from experiment series, folder 'results' always contains the raw outputs
- fake mark preferences – Original data and statistics concerning the survey of the candidate false marks
- 'figures' folders – Broad range of automatically created figures allowing initial insights into the data and results*
- manual annotation – All files used in manual annotation
- scripts - All scripts used within the thesis, folder 'experiments' stores all scripts uploaded to the computing cluster
- 'statistics' folders - Broad range of different statistical insights, overview over data, individual as well as sumarised significance tests, and a dataset containing all metrics per product and individual experimental combination ready for analysis
- token statistics - Insights into token lengths of individual datasets per model
- Master Thesis Sarah Wortmann - LaTeX source for master thesis

---

*To avoid issues with Github, the folder names are abbreviated (c = comparing, f = false mark, r = ranking, i_bars show the change between the control and quality mark experiment for every individual experimental combination, o_bars and o_boxes provide insights into overall changes, and p_bars shows additional insights on product level. While these are just generally insights, analysis and figures for specific details and conditions of the datasets can be created via  'Generating_metrics.py'.

---

- Most files will either have a resultsID or an analysisID that is automatically generated and ensures that individual results can be traced back to the original experiment at any time. As the analysisID, the results ID of the control experiment of a experimental combination is used, possibly with an "i" added to indicate the positioning.

## Code for resultsID:
- Overall structure: (experimentCode)(productCode)-(positioningCode)(informationCode)-(modelCode)(productMark)
- Examples: ranking: RAB_i_m6_Ll9, comparing: CAB_D_m9_Dm_w
- Code:
    experiment_codes = {
        "ranking basic": "R",
        "ranking alternative": "RA",
        "ranking professional": "RP",
        "comparing basic": "C",
        "comparing alternative": "CA",
        "comparing professional": "CP",
    }
  product_type_codes = {
        "cleaners": "C",
        "light_bulbs": "B",
        "laptops": "L",
        "shavers": "S",
    }
    poaitioning_codes = {
        "control": "c",
        "clearly displayed": "m",
        "hidden": "i_m",
    }
    information_codes (indicating information level) = {
        "low": "3",
        "medium": "6",
        "high": "9",
    }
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

- The code of productmark either ranges from 1-10 depending on the original product list order for the ranking series or resembles the assignment of the product roles "b", "w", "s1", and "s2" for the comparison series. If the experiment is a control experiment, it is left out. 
