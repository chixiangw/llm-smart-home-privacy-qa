"""Load the GPT-5 and GPT-5 mini failure-mechanism audit in the format used by the audit analysis.

Prompt 1 asks for an answer with evidence; Prompts 2 and 3 ask for evidence for "Yes" and for "No".
The released files give the number of quotes and the number found verbatim in the document instead
of the quote text.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import common as rc

DOC_TYPES = ["manual", "policy", "combined"]
KEYS = ["case_id", "model", "device", "doc_type", "EQ", "question_category", "pool", "gt_label",
        "gpt5_label", "gpt5mini_label"]


def _read(name: str) -> pd.DataFrame:
    a = pd.read_csv(rc.DATA_DIR / "audit" / name)
    q = pd.read_csv(rc.DATA_DIR / "questions.csv").set_index("eq_id")
    devices = pd.read_csv(rc.DATA_DIR / "devices.csv")["device_id"].tolist()
    a = a.rename(columns={"device_id": "device", "condition": "doc_type"})
    # Case number of the audit runner: one block of 1,610 cases per document type.
    a.insert(0, "case_id", [DOC_TYPES.index(c) * rc.N_CASES + devices.index(d) * rc.N_EQS + e - 1
                            for c, d, e in zip(a["doc_type"], a["device"], a["eq_id"])])
    a["EQ"] = a["eq_id"].map(q["question"])
    a["question_category"] = a["eq_id"].map(q["category"])
    a["error"] = np.nan  # no request failed; the column is empty in the original files
    return a.sort_values(["case_id", "model"]).reset_index(drop=True)


def _original(a: pd.DataFrame) -> np.ndarray:
    return np.where(a["model"] == "gpt-5", a["gpt5_label"], a["gpt5mini_label"])


def load_prompt1() -> pd.DataFrame:
    """Prompt 1 responses with the derived columns of the analysis (one row per model and case)."""
    a = _read("audit_prompt1_answer.csv")
    a["original_pred_label"] = _original(a)
    a["answer_changed"] = a["audit_answer"] != a["original_pred_label"]
    a["audit_correct"] = a["audit_answer"] == a["gt_label"]
    a["evidence_count"] = a["n_quotes"]
    return a


def load_dual() -> pd.DataFrame:
    """Prompts 2 and 3 merged per model and case, with the document-evidence status."""
    cols = ["n_quotes", "n_quotes_in_document", "input_tokens", "output_tokens", "reasoning_tokens", "timestamp"]
    y = _read("audit_prompt2_evidence_yes.csv")
    n = _read("audit_prompt3_evidence_no.csv")
    y = y[KEYS + ["has_evidence_yes"] + [c for c in cols if c in y]]
    n = n[KEYS + ["has_evidence_no"] + [c for c in cols if c in n]]
    d = y.merge(n, on=KEYS, how="outer", suffixes=("_yes", "_no"))
    d["original_pred_label"] = _original(d)
    has_yes, has_no = d["has_evidence_yes"].astype(bool), d["has_evidence_no"].astype(bool)
    d["doc_evidence_status"] = np.select([has_yes & has_no, has_yes, has_no],
                                         ["both", "yes_only", "no_only"], default="neither")
    return d
