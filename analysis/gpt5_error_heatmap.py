"""Candidate for the GPT-5 / GPT-5 mini error heat map (author review, 2026-11-12). Derived folder only.

Same quantity as the published figure: for each model and context condition, the error cases by
ground-truth label (rows) and model answer (columns), as a percentage of that model's errors under
that condition (matched ground truth). Correct answers (diagonal) are not shown.

Design changes:
1. Columns in the paper's order: Policy, Manual, Combined.
2. Designed at the print size of one text column, so that the text stays legible (the published
   file is 1800 pt wide and is scaled down by a factor of about 9).
3. One set of axis titles and tick labels; the number of errors is in each panel title.

Run from this folder: python fig6_error_heatmap_candidate_src.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from iotqa import common as rc

warnings.filterwarnings("ignore")
OUT = rc.out_dir("gpt5_error_heatmap")
man = rc.Manifest("analysis/gpt5_error_heatmap.py", OUT)
man.add_input(rc.MAIN_CSV)
df = rc.load_cases()
MODELS = [("gpt5", "GPT-5"), ("gpt5mini", "GPT-5 mini")]
CONDS = ["policy", "manual", "combined"]
LAB = [rc.YES, rc.NO, rc.UNK]
NAMES = ["Yes", "No", "Unknown"]

rows, mats = [], {}
for m, _ in MODELS:
    for c in CONDS:
        gt = df[rc.gt_col(rc.matched_ref(c))]
        pred = df[rc.pred_col(c, m)]
        err = gt != pred
        n = int(err.sum())
        cnt = np.array([[int(((gt == g) & (pred == p) & err).sum()) for p in LAB] for g in LAB])
        mats[(m, c)] = (cnt, n)
        for i, g in enumerate(NAMES):
            for j, p in enumerate(NAMES):
                if i != j:
                    rows.append(dict(model=m, condition=c, ground_truth=g, answer=p, n=cnt[i, j], n_errors=n,
                                     pct=100 * cnt[i, j] / n))
rc.save_table(pd.DataFrame(rows).round(2), OUT / "fig6_error_heatmap_candidate_values.csv", man)
# regression check against the published figure
assert mats[("gpt5", "manual")][1] == 533 and mats[("gpt5", "manual")][0][2, 1] == 337
assert mats[("gpt5mini", "policy")][1] == 317 and mats[("gpt5mini", "policy")][0][2, 0] == 138

FS = 11
titles = [f"<i>{rc.COND_DISPLAY[c]}</i> ({mats[(m, c)][1]} errors)" for m, _ in MODELS for c in CONDS]
fig = make_subplots(rows=2, cols=3, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.025,
                    vertical_spacing=0.13, subplot_titles=titles)
ZMAX = 65
# Empty cells (correct answers, not shown) use the lowest color of the "Blues" scale, not grey.
EMPTY = "rgb(247,251,255)"
# EMPTY = ""
# EMPTY = "white"
for i, (m, mname) in enumerate(MODELS, start=1):
    for j, c in enumerate(CONDS, start=1):
        cnt, n = mats[(m, c)]
        pct = 100 * cnt / n
        z = pct.astype(float).copy()
        np.fill_diagonal(z, np.nan)
        text = [["" if a == b else f"<b>{pct[a, b]:.0f}%</b><br><span style='font-size:{FS - 1}px'>{cnt[a, b]}</span>"
                 for b in range(3)] for a in range(3)]
        fig.add_trace(go.Heatmap(z=z, x=NAMES, y=NAMES, zmin=0, zmax=ZMAX, colorscale="Blues", showscale=False,
                                 text=text, texttemplate="%{text}", textfont=dict(size=FS), xgap=2, ygap=2,
                                 hoverongaps=False), row=i, col=j)
        fig.update_yaxes(autorange="reversed", showgrid=False, zeroline=False, tickfont=dict(size=FS), row=i, col=j)
        fig.update_xaxes(showgrid=False, zeroline=False, tickfont=dict(size=FS), row=i, col=j)
    ax = fig.get_subplot(i, 1).yaxis.domain
    fig.add_annotation(x=-0.205, y=(ax[0] + ax[1]) / 2, xref="paper", yref="paper", text=f"<b>{mname}</b>",
                       textangle=-90, showarrow=False, font=dict(size=FS + 1), xanchor="center", yanchor="middle")
fig.update_yaxes(title=dict(text="Ground truth", font=dict(size=FS), standoff=2), col=1)
fig.update_xaxes(title=dict(text="LLM answer", font=dict(size=FS), standoff=4), row=2)
for a in fig.layout.annotations[:6]:
    a.font.size = FS
fig.update_layout(template=rc.PLOT_TEMPLATE, width=500, height=285, font=dict(size=FS, color="black"),
                  margin=dict(l=88, r=4, t=15, b=36), plot_bgcolor=EMPTY)
rc.save_fig(fig, OUT / "figure6_gpt5_error_heatmap.pdf", man)
rc.save_fig(fig, OUT / "figure6_gpt5_error_heatmap.png", man, scale=4)
man.write()
print("ok")
