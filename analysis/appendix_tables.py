"""Appendix Tables 5, 16, and 17, written as LaTeX table rows in the paper's format.

Table 5: counts of the annotators' responses (Field1 to Field3) over the four annotator roles
(A1 and A2 for the user manual, A3 and A4 for the privacy policy) and the 1,610 cases.
Table 16: balanced accuracy of each LLM on the cases where the two annotators agreed or disagreed on
Field1, under Manual and Policy (matched ground truth), with the median over the ten LLMs.
Table 17: mean reasoning tokens per audit Prompt 1 query (all 4,830 queries per model), by
ground-truth label (rows) and audit answer (columns), with the number of queries.
"""
import numpy as np
import pandas as pd

from iotqa import audit
from iotqa import common as rc

OUT = rc.LATEX_DIR
OUT.mkdir(parents=True, exist_ok=True)
df = rc.load_cases()

# Table 5
ann = pd.read_csv(rc.DATA_DIR / "annotations" / "annotations.csv")
ann = ann[ann["annotator"].isin(["A1", "A2", "A3", "A4"])]
n = len(ann)
rows = []
for f1 in (0, 1):
    for f2 in (0, 1):
        for f3 in (0, 1):
            k = int(((ann.field1_answer == f1) & (ann.field2_info_available == f2) & (ann.field3_inference == f3)).sum())
            rows.append(f" & {f1} & {f2} & {f3} & & & {k:,} ({100 * k / n:.1f}\\%) \\\\".replace(",", "{,}"))
print(f"Table 5: {n} responses")
(OUT / "dependencies_rows.tex").write_text("\n".join(rows) + "\n")
print("\n".join(rows))

# Table 16 (rows in the order of the paper's table)
ORDER = ["deepseekv3", "claude3haiku", "llama318b", "gemini25flash", "gpt5", "gemini2flash", "gpt5mini",
         "llama4maverick", "gpt4omini", "llama3211b"]
cols = {}
for doc in ("manual", "policy"):
    for agreed in (True, False):
        sub = df[df[f"agreed_f1_{doc}"] == agreed]
        cols[(doc, agreed)] = [rc.balanced_accuracy(sub[rc.gt_col(doc)], sub[rc.pred_col(doc, m)]) for m in ORDER]
        print(f"{doc}, annotators {'agreed' if agreed else 'disagreed'} on Field1: {len(sub)} cases")
rows = [f"{rc.MODEL_DISPLAY[m]:16s} & " + " & ".join(f"{cols[k][i]:.3f}" for k in cols) + r" \\"
        for i, m in enumerate(ORDER)]
rows.append(r"\textbf{Median}  & " + " & ".join(rf"\textbf{{{np.median(v):.3f}}}" for v in cols.values()) + r" \\")
(OUT / "ba_annotator_agreement_rows.tex").write_text("\n".join(rows) + "\n")
print("\n".join(rows))

# Table 17
a = audit.load_prompt1()
LABELS = ["Yes", "No", "Unknown"]


def fmt(x: float) -> str:
    return f"{x:,.0f}".replace(",", "{,}")


rows = []
for gt in LABELS:
    cells = []
    for model in ("gpt-5", "gpt-5-mini"):
        for ans in LABELS:
            s = a[(a.model == model) & (a.gt_label == gt) & (a.audit_answer == ans)]["reasoning_tokens"]
            cells.append(rf"\cell{{{fmt(s.mean())}}}{{{fmt(len(s))}}}")
    rows.append(f"``{gt}'' & " + " & ".join(cells) + r" \\")
(OUT / "reasoning_tokens_grid_rows.tex").write_text("\n".join(rows) + "\n")
print("\n".join(rows))
