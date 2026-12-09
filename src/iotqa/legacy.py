"""Result tables in the column format of the original analysis notebooks.

The notebooks that produced Figure 3, the context-condition tests, the dataset statistics, and the
GPT-5 comparison read three result tables. These functions rebuild the columns that the paper's
analyses use from the released data, with the original column names.
"""
from __future__ import annotations

import pandas as pd

from . import common as rc

PREFIX = {"policy": "policies", "manual": "manuals", "combined": "combined"}
# Release annotator IDs -> original column IDs (A3 was the adjudicating expert in the original files).
SOURCE_ID = {("manual", "A1"): "A1", ("manual", "A2"): "A2", ("manual", "AE"): "A3",
             ("policy", "A3"): "A1", ("policy", "A4"): "A2", ("policy", "AE"): "A3"}
FIELDS = {1: "field1_answer", 2: "field2_info_available", 3: "field3_inference",
          4: "field4_page", 5: "field5_note"}
# Column order of the No Context columns in all_gt_llm_clean_major_data_only.csv.
NOCONTEXT_ORDER = ["gemini2flash", "llama4maverick", "llama3211b", "claude3haiku", "llama318b",
                   "gemini25flash", "gpt5", "deepseekv3", "gpt5mini", "gpt4omini"]


def wc_col(cond: str, model: str) -> str:
    """Original column name of a with-context answer."""
    return f"{PREFIX[cond]}_3way_wholedoc_temp0_{model}"


def nc_col(model: str) -> str:
    """Original column name of a No Context answer."""
    return f"{model}_3way_nocontext_new"


def results_table() -> pd.DataFrame:
    """Columns of combined_all_gt_llm_nov122025_complete_useful.csv (and of all_gt_llm.csv) used
    by the paper's analyses: annotations, three-way ground truth, and the answers of the 10 LLMs."""
    df = rc.load_cases()
    out = pd.DataFrame({"device": df["device"], "question_category": df["category"], "EQ": df["eq"]})
    a = pd.read_csv(rc.DATA_DIR / "annotations" / "annotations.csv")
    a["src"] = [SOURCE_ID[(d, x)] for d, x in zip(a["document"], a["annotator"])]
    key = pd.MultiIndex.from_frame(df[["device", "q_idx"]])
    for doc in ("manual", "policy"):
        for src in ("A1", "A2", "A3"):
            sub = a[(a["document"] == doc) & (a["src"] == src)].set_index(["device_id", "eq_id"]).reindex(key)
            for f, col in FIELDS.items():
                if src == "A3" and f == 4:
                    continue
                out[f"Q{f}_{src}_{doc}"] = sub[col].to_numpy()
            if src == "A2":
                for f in (1, 2):
                    out[f"Q{f}_A12_{doc}_match"] = (out[f"Q{f}_A1_{doc}"] == out[f"Q{f}_A2_{doc}"]).astype(int)
    for ref in ("manual", "policy", "combined"):
        out[f"GT_3way_{ref}"] = df[rc.gt_col(ref)]
    # Two-way ground truth (Yes = 1, otherwise 0): the AE's Field1 for a single document;
    # for Combined, Yes only when the three-way Combined label is Yes.
    out["GT_2way_manual"] = out["Q1_A3_manual"]
    out["GT_2way_policy"] = out["Q1_A3_policy"]
    out["GT_2way_combined"] = (df[rc.gt_col("combined")] == rc.YES).astype(int)
    for cond in ("manual", "policy", "combined"):
        for m in rc.MODELS:
            out[wc_col(cond, m)] = df[rc.pred_col(cond, m)]
    for m in rc.MODELS:
        out[nc_col(m)] = df[rc.pred_col("nocontext", m)]
    return out


def clean_major_table() -> pd.DataFrame:
    """Columns of all_gt_llm_clean_major_data_only.csv."""
    df = rc.load_cases()
    out = pd.DataFrame({"device": df["device"], "question_category": df["category"], "EQ": df["eq"]})
    for ref in ("manual", "policy", "combined"):
        out[f"GT_{ref}"] = df[rc.gt_col(ref)]
    for cond in ("manual", "policy", "combined"):
        for m in rc.MODELS:
            out[f"{cond}_{m}"] = df[rc.pred_col(cond, m)]
    for m in NOCONTEXT_ORDER:
        out[f"nocontext_{m}"] = df[rc.pred_col("nocontext", m)]
    return out


def all_ba() -> pd.DataFrame:
    """Columns of all_ba.csv: per-device balanced accuracy (rounded to 3 decimals) of each LLM under
    each condition, scored against the ground truth of the condition (Combined for No Context)."""
    df = rc.load_cases()
    rows = []
    for dev, g in df.groupby("device", sort=True):
        row = {"device": dev}
        for cond in ("manual", "policy", "combined"):
            for m in rc.MODELS:
                row[wc_col(cond, m)] = rc.legacy_ba_rounded(g[rc.gt_col(cond)], g[rc.pred_col(cond, m)])
        for m in rc.MODELS:
            row[nc_col(m)] = rc.legacy_ba_rounded(g[rc.gt_col("combined")], g[rc.pred_col("nocontext", m)])
        rows.append(row)
    return pd.DataFrame(rows)
