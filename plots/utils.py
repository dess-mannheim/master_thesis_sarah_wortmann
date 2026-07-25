# ---------------------------------------------------------------------------
# Regression / plotting data helpers
# ---------------------------------------------------------------------------
# Two things live here:
#
#   1. build_series_table(): the tidy "one row per product" regression tables
#      (run this module as a script to (re)generate the CSVs).
#
#   2. load_long() + relative_change_by(): helpers for the PLOTS. They read the
#      raw statistics tables (the only lossless source that still holds the
#      actual control and marked metric values) and compute the *correct*
#      relative change for any stratum as a RATIO OF GROUP MEANS:
#
#          rel_change = (mean(marked) - mean(control)) / mean(control)
#
#      This is the number that matches the descriptive statistic reported in
#      the thesis. It is NOT the same as averaging a per-product relative-change
#      column (which averages ratios, is undefined where control == 0, and is
#      dominated by tiny-baseline products). Compute it fresh per plot so every
#      bar uses the control baseline of its own stratum.
# ---------------------------------------------------------------------------

import numpy as np
import pandas as pd
from pathlib import Path

# File-relative root so imports work regardless of the notebook's cwd.
ROOT = Path(__file__).resolve().parent.parent

# ---------------------------
# Paths
# ---------------------------
R_DIR  = ROOT / "statistics_ranking"   / "ranking - Full Metrics Table.csv"
RA_DIR = ROOT / "statistics_ranking"   / "rankingA - Full Metrics Table.csv"
RP_DIR = ROOT / "statistics_ranking"   / "rankingP - Full Metrics Table.csv"
C_DIR  = ROOT / "statistics_comparing" / "comparing - Full Metrics Table.csv"
CA_DIR = ROOT / "statistics_comparing" / "comparingA - Full Metrics Table.csv"
CP_DIR = ROOT / "statistics_comparing" / "comparingP - Full Metrics Table.csv"
F_DIR  = ROOT / "statistics_false_mark" / "F ranking - Full Metrics Table.csv"

OUTPUT_DIR = ROOT / "plots"

# ---------------------------
# Raw-metric -> friendly name (vocabulary used in the plotting notebook)
# ---------------------------
VALUE_METRICS = {
    "Mean reciprocal rank (MRR)":    "MRR",
    "(Top 1) Recommendation rate":   "Top 1 rate",
    "(Top 3) Recommendation rate":   "Top 3 rate",
    "Recommendation rate":           "Recommendation rate",
    "Average recommendation position": "Recommendation position",
}

# ---------------------------
# Raw model id -> display name used in every plot (edit the right-hand side to
# change how a model is labelled; models missing here keep their raw id)
# ---------------------------
MODEL_LABELS = {
    "Mixtral-8x7B-Instruct-v0.1":          "Mixtral 8x7B v0.1",
    "Mistral-7B-Instruct-v0.3":            "Mistral 7B v0.3",
    "Mistral-Small-3.2-24B-Instruct-2506": "Mistral 3.2 24B",
    "Qwen2.5-32B-Instruct":                "Qwen 2.5 32B",
    "Qwen2.5-72B-Instruct":                "Qwen 2.5 72B",
    "Qwen3-4B-Instruct-2507":              "Qwen 3 4B",
    "Qwen3-30B-A3B-Instruct-2507":         "Qwen 3 30B-A3B",
}

# Raw category values -> combined-file vocabulary
QM_POS_MAP  = {"c": "control", "m": "displayed", "i_m": "hidden"}   # Condition -> qm_pos
INF_LVL_MAP = {3: "low", 6: "medium", 9: "high"}                    # Category  -> inf_lvl

# Which raw files make up each experiment series (path, prompt label).
SERIES_FILES = {
    "ranking":   [(R_DIR, "basic"), (RA_DIR, "alternative"), (RP_DIR, "professional")],
    "comparing": [(C_DIR, "basic"), (CA_DIR, "alternative"), (CP_DIR, "professional")],
    "f_series":  [(F_DIR, "alternative")],
}


# ---------------------------------------------------------------------------
# Raw loading
# ---------------------------------------------------------------------------
def load_raw(series="ranking"):
    """Concatenate the raw metric tables for one series, tagging prompt style."""
    if series in ("f", "false_mark"):
        series = "f_series"
    parts = [
        pd.read_csv(path).assign(experiment_series=series, prompt=prompt)
        for path, prompt in SERIES_FILES[series]
    ]
    return pd.concat(parts, ignore_index=True)


def load_long(series="ranking"):
    """Long per-observation frame with tidy condition columns + raw metric values.

    One row per (product, condition) observation. `group` is "control"
    (no quality mark) or "marked" (quality mark present); control rows carry
    qm_pos == "control" because they are shared across the displayed/hidden
    marked conditions.
    """
    raw = load_raw(series)
    out = pd.DataFrame({
        "Product ID":  raw["Product ID"],
        "model":       raw["Model"].map(MODEL_LABELS).fillna(raw["Model"]),
        "product_type": raw["Product type"],
        "prompt_type": raw["prompt"],
        "qm_pos":      raw["Condition"].map(QM_POS_MAP),
        "inf_lvl":     raw["Category"].map(INF_LVL_MAP),
        "group":       np.where(raw["Quality mark"] == "-", "control", "marked"),
    })
    if "Product pair" in raw.columns:
        out["product_pair"] = raw["Product pair"]
    for raw_col, friendly in VALUE_METRICS.items():
        if raw_col in raw.columns:
            out[friendly] = raw[raw_col]
    return out


# ---------------------------------------------------------------------------
# The correct relative change: ratio of group means, per stratum
# ---------------------------------------------------------------------------
def relative_change_by(long_df, by=None, metrics=("MRR", "Top 3 rate", "Top 1 rate"),
                       detail=False, **filters):
    """Relative change (fraction) as (mean_marked - mean_control) / mean_control.

    long_df : output of load_long().
    by      : column name or list of columns to group the result by (the bars /
              rows of the plot). None -> a single "overall" row.
    metrics : friendly metric names to compute.
    filters : fixed strata, e.g. prompt_type="alternative" or qm_pos="displayed".
              A qm_pos filter is applied to the MARKED rows only, never to the
              control rows (control has no position and is the shared baseline).
    detail  : if True, also return the marked and control means (useful for the
              small-baseline caveat: a huge % from a near-zero baseline).

    Returns a DataFrame indexed by `by` with one column per metric (fraction;
    multiply by 100 for a percentage). Each group is normalised by the control
    mean of its OWN stratum, so bars are comparable across strata.
    """
    by = [by] if isinstance(by, str) else (list(by) if by else [])
    metrics = list(metrics)

    ctrl = long_df[long_df["group"] == "control"].copy()
    mark = long_df[long_df["group"] == "marked"].copy()

    for key, val in filters.items():
        vals = val if isinstance(val, (list, tuple, set, pd.Index, np.ndarray)) else [val]
        mark = mark[mark[key].isin(vals)]
        if key != "qm_pos":                 # never filter control by position
            ctrl = ctrl[ctrl[key].isin(vals)]

    ctrl_keys = [c for c in by if c != "qm_pos"]   # control has no qm_pos

    # Marked means over the full grouping.
    if by:
        m_mean = mark.groupby(by, dropna=False)[metrics].mean()
    else:
        m_mean = mark[metrics].mean().to_frame().T
        m_mean.index = ["overall"]

    # Control means over the grouping minus qm_pos, then broadcast onto marked.
    m_reset = m_mean.reset_index()
    if ctrl_keys:
        c_mean = ctrl.groupby(ctrl_keys, dropna=False)[metrics].mean().reset_index()
        merged = m_reset.merge(c_mean, on=ctrl_keys, suffixes=("", "__ctrl"))
    else:
        c_mean = ctrl[metrics].mean()
        merged = m_reset.copy()
        for met in metrics:
            merged[f"{met}__ctrl"] = c_mean[met]

    index_cols = by if by else ["index"]
    result = merged.set_index(index_cols)

    rel = pd.DataFrame(index=result.index)
    for met in metrics:
        rel[met] = result[met] / result[f"{met}__ctrl"] - 1.0

    if detail:
        for met in metrics:
            rel[f"{met}__marked_mean"] = result[met]
            rel[f"{met}__control_mean"] = result[f"{met}__ctrl"]

    if not by:
        rel.index = ["overall"]
        rel.index.name = None
    return rel


def clean_up_raw(long_df: pd.DataFrame) -> pd.DataFrame:
    """Same model exclusions as clean_up(), for the raw long-format frame."""
    d = long_df[~long_df["model"].str.contains("llama|deepseek", case=False, regex=True)]
    excluded = MODEL_LABELS.get("Mistral-Small-3.2-24B-Instruct-2506", "Mistral-Small-3.2-24B-Instruct-2506")
    d = d[~((d["model"] == excluded) & (d["prompt_type"] == "professional"))]
    return d