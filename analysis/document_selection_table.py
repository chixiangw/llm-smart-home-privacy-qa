"""Table 3 of the paper: per-question selection of the context document.

Builds the data rows of Table 3 from outputs/document_selection/ (written by document_selection.py)
and writes them to outputs/document_selection/item7c_latex/table4_with_loqo_rows.tex (the file name
comes from an earlier draft of the paper, in which this was Table 4). Also prints the gains over the
Policy baseline that the text of Section 6.5 reports.

Panel (a) covers the information-available cases and panel (b) the information-unavailable cases.
For each panel, the columns are: Policy (LLM), leave-one-device-out (LLM, human), leave-one-question-out
(LLM, human), and all-device (LLM, human). The LLM columns give balanced accuracy. The human columns
give standard accuracy with invalid annotator responses dropped, as in the published table.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from iotqa import common as rc

E7 = rc.DERIVED_ROOT / "document_selection"
OUT = E7 / "item7c_latex"
# (method, score column) in Table 4 order, panel (a) then panel (b)
LAYOUT = [(p, m, who) for p in "ab"
          for m, who in [("policy", "llm"), ("lodo", "llm"), ("lodo", "human"), ("loqo_cat", "llm"),
                         ("loqo_cat", "human"), ("all_device", "llm"), ("all_device", "human")]]
COLUMN = {("a", "llm"): "llm_a", ("a", "human"): "human_a_acc_invalid_dropped",
          ("b", "llm"): "llm_b", ("b", "human"): "human_b_invalid_dropped"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    man = rc.Manifest("analysis/document_selection_table.py", OUT,
                      notes="Table 3 rows with leave-one-question-out columns")
    src, gains = E7 / "e7_scores_long.csv", E7 / "e7_gain_summary.csv"
    man.add_input(src)
    man.add_input(gains)

    r = pd.read_csv(src)
    r = r[r.reference == "matched"]
    t = pd.DataFrame({f"({p}) {m} {who}": r[r.method == m].set_index("model")[COLUMN[(p, who)]] * 100
                      for p, m, who in LAYOUT}).reindex(rc.MODELS)
    t.loc["Mean"] = t.mean()
    t.index = [rc.MODEL_DISPLAY.get(i, i) for i in t.index]
    t = t.round(1)
    csv = OUT / "table4_with_loqo.csv"
    t.to_csv(csv)
    man.add_output(csv)

    rows = []
    for model, v in t.iterrows():
        if model == "Mean":
            rows.append("\\midrule")
            rows.append("\\textbf{Mean} & " + " & ".join(f"\\textbf{{{x:.1f}}}" for x in v) + " \\\\")
        else:
            rows.append(f"{model:<16} & " + " & ".join(f"{x:.1f}" for x in v) + " \\\\")
    tex = OUT / "table4_with_loqo_rows.tex"
    tex.write_text("\n".join(rows) + "\n", encoding="utf-8")
    man.add_output(tex)
    man.write()
    print("\n".join(rows))

    g = pd.read_csv(gains)
    show = g[(g.reference == "matched") & g.method.isin(["lodo", "loqo_cat", "all_device"])]
    print(show[["panel", "method", "n_llms_improved", "n_llms_hurt", "mean_gain_pp"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
