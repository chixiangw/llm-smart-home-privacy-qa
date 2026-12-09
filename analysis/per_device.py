"""Appendix figure: balanced accuracy per device for each context condition (mean over the 10 LLMs).

Generated from the cells [0, 1, 2, 3] of the authors' notebook per device/per_device.ipynb; the cell code is unchanged except
for data loading (released data through iotqa.legacy) and output paths.
"""
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from iotqa import common as rc
from iotqa import legacy
from iotqa.common import display  # noqa: F401

warnings.filterwarnings("ignore")
OUT = rc.out_dir("per_device")
rc.LATEX_DIR.mkdir(parents=True, exist_ok=True)


# %% Notebook cell 0
import pandas as pd
import numpy as np
from pathlib import Path
import plotly.express as px

import plotly.graph_objects as go
from plotly.subplots import make_subplots


df = legacy.clean_major_table()


# %% Notebook cell 1
def balanced_accuracy(gt, preds):
    # variables: gt: list of ground truth labels, preds: list of predicted labels
    classes = sorted(set(gt))

    recalls = []

    for c in classes:
        # count TP and FN for class c
        TP = 0
        FN = 0
        for g, p in zip(gt, preds):
            if g == c:
                if p == c:
                    TP += 1
                else:
                    FN += 1

        recall_c = TP / (TP + FN)
        recalls.append(recall_c)

    return round(sum(recalls) / len(recalls), 3)


# %% Notebook cell 2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import recall_score

# -------------------------
# Config
# -------------------------
DOC_PREFIXES = {
    "policy": "policy_",
    "manual": "manual_",
    "combined": "combined_",
    "no context": "nocontext_",
}
DOC_TYPE_ORDER = ["policy", "manual", "combined", "no context"]
DOC_TYPE_DISPLAY = {
    "policy": "Policy-Only",
    "manual": "Manual-Only",
    "combined": "Combined",
    "no context": "No Context",
}
# DOC_TYPE_COLORS = {
#     "policy": "#4E79A7",
#     "manual": "#59A14F",
#     "combined": "#E15759",
#     "no context": "#B07AA1",
# }
# [2026-12-04 camera-ready palette] One color per context document, shared with Figures 7 and 8 (and suggested for
# Figures 1 and 2): Policy = blue, Manual = amber, Combined = teal, No Context = neutral grey
# (no document). Replaces the Dark2 colorway that is commented out in update_layout below.
# Validator (Machado 2009 simulation, OKLab x100), adjacent bars: worst CVD dE 11.4, worst normal-vision dE 16.9.
DOC_TYPE_COLORS_2026DEC = {
    "policy": "#2F6CA8",
    "manual": "#E3A239",
    "combined": "#2E9A87",
    "no context": "#A9B2BD",
}
# [2026-12-04 round 2: Okabe-Ito, option B]
# Original Okabe-Ito colors, same meaning as in Figure 8 option B, with the same color -> hatch pairs as
# Figures 7 and 8. No Context grey #C8C8C8 (a darker grey, #9E9E9E, is too close to pink under deuteranopia).
# Set USE_HATCH_OKABE = False to drop the hatches and keep only the colors.
DOC_TYPE_COLORS_OKABE = {
    "policy": "#009E73",
    "manual": "#CC79A7",
    "combined": "#0072B2",
    "no context": "#C8C8C8",
}
DOC_TYPE_HATCH_OKABE = {"policy": "\\", "manual": "x", "combined": "/", "no context": ""}
OKABE_HATCH = dict(fillmode="overlay", fgcolor="rgba(255,255,255,0.62)", size=7, solidity=0.18)
USE_HATCH_OKABE = True
DEVICE_LABELS = {
    "amazon": "Amazon<br>Echo Dot 5th Gen",
    "apple": "Apple<br>HomePod",
    "aqara": "Aqara<br>Presence Sensor FP2",
    "arlo": "Arlo<br>Pro 5S",
    "blink": "Blink<br>Mini 2",
    "bose": "Bose<br>Portable Speaker",
    "denon": "Denon<br>Home 150",
    "eufy": "Eufy<br>Entry Sensor",
    "eve": "Eve<br>Cam",
    "google": "Google<br>Nest Cam",
    "kasa": "Kasa<br>Dimmer",
    "tapo": "Tapo<br>S500",
    "treatlife": "Treatlife<br>SS01S",
    "yale": "Yale<br>Assure Lock 2",
}
GT_COL_BY_DOC = {
    "policy": "GT_policy",
    "manual": "GT_manual",
    "combined": "GT_combined",
    "no context": "GT_combined",  # as specified
}
CLASSES = [0, 1, 2]


def balanced_accuracy_3class(y_true, y_pred) -> float:
    y_true = pd.to_numeric(pd.Series(y_true), errors="coerce")
    y_pred = pd.to_numeric(pd.Series(y_pred), errors="coerce")
    valid = y_true.notna() & y_pred.notna()
    if valid.sum() == 0:
        return np.nan
    # return recall_score(y_true[valid], y_pred[valid], labels=CLASSES, average="macro", zero_division=0)  # before 2026-12-09: a class absent from the ground truth counted as recall 0
    # [2026-12-09] Average recall over the classes present in the ground truth, as in all other results
    # (only the Eufy manual lacks a class: it has no "No" label).
    present = sorted(y_true[valid].unique())
    return recall_score(y_true[valid], y_pred[valid], labels=present, average="macro", zero_division=0)


def get_model_columns_by_doc(data: pd.DataFrame, prefix_map: dict[str, str]) -> dict[str, dict[str, str]]:
    """
    Returns mapping:
    {
      doc_type: {model_name: full_column_name}
    }
    """
    out = {}
    for doc_type, prefix in prefix_map.items():
        cols = [c for c in data.columns if c.startswith(prefix)]
        model_map = {c[len(prefix):]: c for c in cols}
        out[doc_type] = model_map
    return out


# -------------------------
# Prepare dataframe
# -------------------------
plot_df = df.copy()
if "device" not in plot_df.columns:
    raise ValueError("Column 'device' is required in df.")

model_cols_by_doc = get_model_columns_by_doc(plot_df, DOC_PREFIXES)

# Use the intersection so each doc type is compared across the same model set
common_models = set.intersection(*[set(v.keys()) for v in model_cols_by_doc.values()])
if not common_models:
    raise ValueError("No common models found across policy/manual/combined/no-context columns.")

common_models = sorted(common_models)

# -------------------------
# Per-device, per-doc, per-model BA
# -------------------------
rows = []
for doc_type in DOC_TYPE_ORDER:
    gt_col = GT_COL_BY_DOC[doc_type]
    if gt_col not in plot_df.columns:
        raise ValueError(f"Missing ground truth column '{gt_col}' for doc type '{doc_type}'.")

    for dev, sub_dev in plot_df.groupby("device"):
        for model in common_models:
            pred_col = model_cols_by_doc[doc_type][model]
            ba = balanced_accuracy_3class(sub_dev[gt_col], sub_dev[pred_col])
            rows.append({
                "device": dev,
                "doc_type": doc_type,
                "model": model,
                "balanced_accuracy": ba,
            })

res = pd.DataFrame(rows)

# Mean/std across all LLMs per device and doc type
summary = (
    res.groupby(["device", "doc_type"], as_index=False)["balanced_accuracy"]
    .agg(mean_ba="mean", std_ba="std")
)
summary["std_ba"] = summary["std_ba"].fillna(0.0)

# Sort device labels by mean BA for 'no context'
sort_ref = (
    summary[summary["doc_type"] == "no context"]
    .set_index("device")["mean_ba"]
    .sort_values(ascending=False)
)
device_order = sort_ref.index.tolist()

# Include any remaining devices not present in 'no context' (just in case)
all_devices = summary["device"].drop_duplicates().tolist()
for d in all_devices:
    if d not in device_order:
        device_order.append(d)

device_display_order = [DEVICE_LABELS.get(device, device.title()) for device in device_order]

# -------------------------
# Plotly grouped bar chart
# -------------------------
fig = go.Figure()

for doc_type in DOC_TYPE_ORDER:
    sub = summary[summary["doc_type"] == doc_type].set_index("device")

    y_vals = [sub.loc[d, "mean_ba"] if d in sub.index else np.nan for d in device_order]
    err_vals = [sub.loc[d, "std_ba"] if d in sub.index else 0.0 for d in device_order]

    fig.add_trace(
        go.Bar(
            name=DOC_TYPE_DISPLAY[doc_type],
            x=device_display_order,
            y=y_vals,
            error_y=dict(type="data", array=err_vals, visible=True),
            # marker=dict(color=DOC_TYPE_COLORS[doc_type]),
            # marker=dict(color=DOC_TYPE_COLORS_2026DEC[doc_type]),  # [2026-12-04 camera-ready palette] first proposal
            marker=dict(  # [2026-12-04 round 2: Okabe-Ito, option B]
                color=DOC_TYPE_COLORS_OKABE[doc_type],
                pattern=dict(shape=DOC_TYPE_HATCH_OKABE[doc_type] if USE_HATCH_OKABE else "", **OKABE_HATCH),
            ),
        )
    )

fig.update_layout(
    barmode="group",
    # title="Per-Device Mean Balanced Accuracy Across LLMs (with Std)",
    xaxis_title="Device",
    yaxis_title="Mean Balanced Accuracy (+/- Std)",
    yaxis=dict(range=[0, 1]),
    font=dict(size=16),
    legend_title="Context Document",
    template="plotly_white",
    width=1480,
    height=480,
    margin=dict(l=70, r=40, t=20, b=100),
    # colorway= px.colors.qualitative.Dark2,  # [2026-12-04 camera-ready palette] previous palette; colors are now set per trace
    # plot_bgcolor="#FAFAF7",
    # paper_bgcolor="#FAFAF7",
)
fig.update_xaxes(tickangle=15, automargin=True)

fig.show()

summary.sort_values(["doc_type", "mean_ba"], ascending=[True, False]).head(20)


# %% Notebook cell 3
# save this fig as PDF, with scale 2, in the same directory of this notebook

output_dir = OUT

output_dir.mkdir(parents=True, exist_ok=True)
# rc.save_fig(fig, output_dir / "per_device_ba.pdf", scale=2)  # previous palette (file in the paper before 2026-12-04)
# rc.save_fig(fig, output_dir / "per_device_ba_20261204.pdf", scale=2)  # [2026-12-04 camera-ready palette] first proposal
# rc.save_fig(fig, output_dir / "per_device_ba_20261204_okabe.pdf", scale=2)  # [2026-12-04 round 2: Okabe-Ito, option B]
rc.save_fig(fig, output_dir / "per_device_ba_20261209.pdf", scale=2)  # [2026-12-09] Okabe-Ito option B; Eufy manual recall over present classes
