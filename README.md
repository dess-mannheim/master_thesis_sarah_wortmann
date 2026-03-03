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

* To avoid issues with Github, the folder names are abbreviated (c = comparing, f = false mark, r = ranking, i_bars show the change between the control and quality mark experiment for every individual experimental combination, o_bars and o_boxes provide insights into overall changes, and p_bars shows additional insights on product level. While these are just generally insights, analysis and figures for specific details and conditions of the datasets can be created via  'Generating_metrics.py'

