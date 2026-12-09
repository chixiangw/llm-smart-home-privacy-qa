"""E8-f. Figure 5 candidate for author review (2026-11-12). Derived folder only; the paper is not changed.

Same values as the published figure (matched reference): Delta BA = BA(context) - BA(No Context)
per EQ category and LLM; the last column is the median over the ten LLMs.

Changes that aim at the reviewer's comment that the figure is dense:
1. Rows are grouped by the result of the published Manual-versus-Policy test (Table 11, one-sided
   Wilcoxon over the ten LLMs, p < 0.05): Policy more accurate, no significant difference, Manual
   more accurate (Policy first, as in the other figures and tables). Rows ascend in the median of
   (Manual - Policy).
2. The median column is separated from the LLM tiles and wider; its values have two decimals.
3. The LLM columns follow the brand order of the other figures.
4. Larger fonts relative to the figure size (the figure is designed at its print aspect ratio).

Run from this folder: python e8f_fig5_candidate_src.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from iotqa import common as rc
from iotqa import analyses as an

warnings.filterwarnings("ignore")
OUT = rc.out_dir("category_heatmap")
man = rc.Manifest("analysis/category_heatmap.py", OUT)
man.add_input(rc.MAIN_CSV)
df = rc.load_cases()
ORDER = rc.MODELS_BY_BRAND
SHORT = {"Manufacturer Contact Information": "Manufacturer Contact Info"}

nc = an.category_scores(df, "nocontext", legacy_round=False, models=ORDER)
delta = {}
for c in rc.WITH_CONTEXT:
    d = an.category_scores(df, c, legacy_round=False, models=ORDER) - nc
    d["median"] = d[ORDER].median(axis=1)
    delta[c] = d

tst = an.category_manual_vs_policy(df).set_index("category")
group = pd.Series("none", index=tst.index)
group[tst.sig_one_sided_uncorrected & (tst.direction == "Manual")] = "manual"
group[tst.sig_one_sided_uncorrected & (tst.direction == "Policy")] = "policy"
diff = tst["median_diff_manual_minus_policy"]
GROUPS = [("policy", "<i>Policy</i> better"), ("none", "No sig. diff."), ("manual", "<i>Manual</i> better")]
# Policy first, as in the other figures and tables: rows ascend in (Manual - Policy)
cats = {g: diff[group == g].sort_values(ascending=True).index.tolist() for g, _ in GROUPS}
assert [len(cats[g]) for g, _ in GROUPS] == [10, 5, 6], {g: len(v) for g, v in cats.items()}
order_table = pd.DataFrame([(g, c, diff[c]) for g, _ in GROUPS for c in cats[g]],
                           columns=["group", "category", "median_manual_minus_policy"])
rc.save_table(order_table.round(4), OUT / "e8f_fig5_candidate_row_order.csv", man)

n = len(ORDER)
FS = 11
fig = make_subplots(rows=3, cols=3, shared_xaxes=True, shared_yaxes=True,
                    row_heights=[len(cats[g]) for g, _ in GROUPS],
                    horizontal_spacing=0.012, vertical_spacing=0.028,
                    subplot_titles=["BA(<i>Policy</i>) − BA(<i>No Context</i>)", "BA(<i>Manual</i>) − BA(<i>No Context</i>)",
                                    "BA(<i>Combined</i>) − BA(<i>No Context</i>)"])
ZMAX = 1.0
for i, (g, glabel) in enumerate(GROUPS, start=1):
    labels = [SHORT.get(c, c) for c in cats[g]]
    for j, c in enumerate(["policy", "manual", "combined"], start=1):
        d = delta[c].reindex(cats[g])
        fig.add_trace(go.Heatmap(z=d[ORDER].to_numpy(), x=list(range(n)), y=labels, zmin=-ZMAX, zmax=ZMAX,
                                 colorscale="RdBu", xgap=1, ygap=1, showscale=(i == 1 and j == 3),
                                 colorbar=dict(title=dict(text="ΔBA", font=dict(size=FS)), len=0.9, y=0.5,
                                               thickness=10, tickfont=dict(size=FS - 1), x=1.005)),
                      row=i, col=j)
        zm = d[["median"]].to_numpy()
        txt = [[f"<b>{v:+.2f}</b>"] for v in zm[:, 0]]
        # one wide column for the median, separated from the LLM tiles by a gap
        fig.add_trace(go.Heatmap(z=zm, x=[n - 0.3, n + 2.1], y=labels, zmin=-ZMAX, zmax=ZMAX, colorscale="RdBu",
                                 showscale=False, text=txt, texttemplate="%{text}", textfont=dict(size=FS - 1),
                                 ygap=1), row=i, col=j)
        fig.update_xaxes(tickvals=list(range(n)) + [n + 0.9],
                         ticktext=[rc.MODEL_DISPLAY[m] for m in ORDER] + ["<b>Median</b>"],
                         tickangle=-32, tickfont=dict(size=FS - 1), showgrid=False, zeroline=False,
                         range=[-0.5, n + 2.1], row=i, col=j)
        fig.update_yaxes(autorange="reversed", tickfont=dict(size=FS), showgrid=False, zeroline=False, row=i, col=j)
    # group label at the far left, rotated
    ax = fig.get_subplot(i, 1).yaxis.domain
    fig.add_annotation(x=-0.25, y=(ax[0] + ax[1]) / 2, xref="paper", yref="paper", text=glabel, textangle=-90,
                       showarrow=False, font=dict(size=FS), align="center", xanchor="center", yanchor="middle")
    fig.add_shape(type="line", xref="paper", yref="paper", x0=-0.226, x1=-0.226, y0=ax[0] + 0.005, y1=ax[1] - 0.005,
                  line=dict(color="black", width=1))
for a in fig.layout.annotations[:3]:
    a.font.size = FS + 1
fig.update_layout(template=rc.PLOT_TEMPLATE, width=1000, height=432, font=dict(size=FS, color="black"),
                  margin=dict(l=200, r=45, t=15, b=20), plot_bgcolor="white")
rc.save_fig(fig, OUT / "figure5_category_heatmap.pdf", man)
rc.save_fig(fig, OUT / "figure5_category_heatmap.png", man, scale=3)
man.notes = {"row_groups": cats, "test": "published Table 11 test (one-sided Wilcoxon over ten LLMs, p < 0.05, uncorrected)"}
man.write()
print(order_table.round(3).to_string())
