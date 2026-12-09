"""Figure 4 (balanced accuracy on information-available and information-unavailable cases, with and without context).

Generated from the cells [0, 1, 2, 3, 4, 5, 6, 8] of the authors' notebook info_availability/info_available_vs_unavailable_cases_boxplot_v3.1.1.ipynb; the cell code is unchanged except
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
OUT = rc.out_dir("info_availability")
rc.LATEX_DIR.mkdir(parents=True, exist_ok=True)


# %% Notebook cell 0
# A different definition of agreement of availability,
# In v2.1, the agreement of availability is df["Q2_A3_manual"] == 1
# In this v2.2, the agreement of availability is (df["Q2_A1_manual"] == 1) & (df["Q2_A2_manual"] == 1)

# v2.2.x's data: for the df_info_available_in_manual, for each model, there are 14 data points, each represents the average balanced accuracies across all input document types, includes both manual or policy.
# v2.2 plot each of the four figs separately.
# v2.2.1 plots them together as subplots.

# v3.1.x's data: for the df_info_available_in_manual, for each model, there are 28 data points, each represents the average balanced accuracies across all one document types, either manual, or policy.


# The latest four groups of data, by the info-availability of input document: 

# The input document is single document, and information available in either manual or policy vs. no context
    # df_info_available_in_manual, columns 'manuals_3way_wholedoc_temp0_'; and df_info_available_in_policy, columns 'policies_3way_wholedoc_temp0_'
# The input document is single document, and information unavailable in either manual or policy vs. no context
    # df_info_unavailable_in_manual, columns 'manuals_3way_wholedoc_temp0_'; and df_info_unavailable_in_policy, columns 'policies_3way_wholedoc_temp0_'
# The input document is combined document, and information available vs. no context
    # df_info_available_in_either_manual_or_policy, columns 'combined_3way_wholedoc_temp0_'
# The input document is combined document, and information unavailable vs. no context
    # df_info_unavailable_in_either_manual_or_policy, columns 'combined_3way_wholedoc_temp0_'



import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

base_dir = "../../../../data/results/combined_gt_llm_nov122025/"

all_gt_llm_file = base_dir + "all_gt_llm.csv"

df = legacy.results_table()


columns_to_keep = [
'device', 'question_category', 'EQ', 
'Q1_A1_manual','Q2_A1_manual','Q3_A1_manual','Q4_A1_manual','Q5_A1_manual','Q1_A2_manual','Q2_A2_manual','Q3_A2_manual','Q4_A2_manual','Q5_A2_manual','Q1_A12_manual_match','Q2_A12_manual_match','Q1_A3_manual','Q2_A3_manual','Q3_A3_manual','Q5_A3_manual','Q1_A1_policy','Q2_A1_policy','Q3_A1_policy','Q4_A1_policy','Q5_A1_policy','Q1_A2_policy','Q2_A2_policy','Q3_A2_policy','Q4_A2_policy','Q5_A2_policy','Q1_A12_policy_match','Q2_A12_policy_match','Q1_A3_policy','Q2_A3_policy','Q3_A3_policy','Q5_A3_policy', 
'GT_3way_manual','GT_3way_policy','GT_3way_combined',
'manuals_3way_wholedoc_temp0_deepseekv3', 'manuals_3way_wholedoc_temp0_claude3haiku', 'manuals_3way_wholedoc_temp0_llama318b', 'manuals_3way_wholedoc_temp0_gemini25flash', 'manuals_3way_wholedoc_temp0_gpt5', 'manuals_3way_wholedoc_temp0_gemini2flash', 'manuals_3way_wholedoc_temp0_gpt5mini', 'manuals_3way_wholedoc_temp0_llama4maverick', 'manuals_3way_wholedoc_temp0_gpt4omini', 'manuals_3way_wholedoc_temp0_llama3211b',
'policies_3way_wholedoc_temp0_deepseekv3', 'policies_3way_wholedoc_temp0_claude3haiku', 'policies_3way_wholedoc_temp0_llama318b', 'policies_3way_wholedoc_temp0_gemini25flash', 'policies_3way_wholedoc_temp0_gpt5', 'policies_3way_wholedoc_temp0_gemini2flash', 'policies_3way_wholedoc_temp0_gpt5mini', 'policies_3way_wholedoc_temp0_llama4maverick', 'policies_3way_wholedoc_temp0_gpt4omini', 'policies_3way_wholedoc_temp0_llama3211b',
'combined_3way_wholedoc_temp0_deepseekv3', 'combined_3way_wholedoc_temp0_claude3haiku', 'combined_3way_wholedoc_temp0_llama318b', 'combined_3way_wholedoc_temp0_gemini25flash', 'combined_3way_wholedoc_temp0_gpt5', 'combined_3way_wholedoc_temp0_gemini2flash', 'combined_3way_wholedoc_temp0_gpt5mini', 'combined_3way_wholedoc_temp0_llama4maverick', 'combined_3way_wholedoc_temp0_gpt4omini', 'combined_3way_wholedoc_temp0_llama3211b',
'gemini2flash_3way_nocontext_new', 'llama4maverick_3way_nocontext_new', 'llama3211b_3way_nocontext_new', 'claude3haiku_3way_nocontext_new', 'llama318b_3way_nocontext_new', 'gemini25flash_3way_nocontext_new', 'gpt5_3way_nocontext_new', 'deepseekv3_3way_nocontext_new', 'gpt5mini_3way_nocontext_new', 'gpt4omini_3way_nocontext_new'
]

df_info_available_in_manual = df.loc[(df["Q2_A1_manual"] == 1) & (df["Q2_A2_manual"] == 1)].copy()[columns_to_keep].reset_index(drop=True)
print("df_info_available_in_manual.shape:", df_info_available_in_manual.shape)
df_info_available_in_policy = df.loc[(df["Q2_A1_policy"] == 1) & (df["Q2_A2_policy"] == 1)].copy()[columns_to_keep].reset_index(drop=True)
print("df_info_available_in_policy.shape:", df_info_available_in_policy.shape)
df_info_available_in_either_manual_or_policy = df.loc[(df["Q2_A1_manual"] == 1) & (df["Q2_A2_manual"] == 1) | (df["Q2_A1_policy"] == 1) & (df["Q2_A2_policy"] == 1)].copy()[columns_to_keep].reset_index(drop=True)
print("df_info_available_in_either_manual_or_policy.shape:", df_info_available_in_either_manual_or_policy.shape)
df_info_available_in_both_manual_and_policy = df.loc[(df["Q2_A1_manual"] == 1) & (df["Q2_A2_manual"] == 1) & (df["Q2_A1_policy"] == 1) & (df["Q2_A2_policy"] == 1)].copy()[columns_to_keep].reset_index(drop=True)
print("df_info_available_in_both_manual_and_policy.shape:", df_info_available_in_both_manual_and_policy.shape)

df_info_unavailable_in_manual = df.loc[(df["Q2_A1_manual"] == 0) & (df["Q2_A2_manual"] == 0)].copy()[columns_to_keep].reset_index(drop=True)
print("df_info_unavailable_in_manual.shape:", df_info_unavailable_in_manual.shape)
df_info_unavailable_in_policy = df.loc[(df["Q2_A1_policy"] == 0) & (df["Q2_A2_policy"] == 0)].copy()[columns_to_keep].reset_index(drop=True)
print("df_info_unavailable_in_policy.shape:", df_info_unavailable_in_policy.shape)
df_info_unavailable_in_either_manual_or_policy = df.loc[(df["Q2_A1_manual"] == 0) & (df["Q2_A2_manual"] == 0) & (df["Q2_A1_policy"] == 0) & (df["Q2_A2_policy"] == 0)].copy()[columns_to_keep].reset_index(drop=True)
print("df_info_unavailable_in_either_manual_or_policy.shape:", df_info_unavailable_in_either_manual_or_policy.shape)

print("")

# # info-available
# df_info_available_in_manual = df.loc[df["Q2_A3_manual"] == 1].copy()[columns_to_keep].reset_index(drop=True)
# print("df_info_available_in_manual.shape:", df_info_available_in_manual.shape)
# df_info_available_in_policy = df.loc[df["Q2_A3_policy"] == 1].copy()[columns_to_keep].reset_index(drop=True)
# print("df_info_available_in_policy.shape:", df_info_available_in_policy.shape)
# df_info_available_in_either_manual_or_policy = df.loc[(df["Q2_A3_manual"] == 1) | (df["Q2_A3_policy"] == 1)].copy()[columns_to_keep].reset_index(drop=True)
# print("df_info_available_in_either_manual_or_policy.shape:", df_info_available_in_either_manual_or_policy.shape)
# df_info_available_in_both_manual_and_policy = df.loc[(df["Q2_A3_manual"] == 1) & (df["Q2_A3_policy"] == 1)].copy()[columns_to_keep].reset_index(drop=True)
# print("df_info_available_in_both_manual_and_policy.shape:", df_info_available_in_both_manual_and_policy.shape)

# # info-unavailable
# df_info_unavailable_in_manual = df.loc[df["Q2_A3_manual"] == 0].copy()[columns_to_keep].reset_index(drop=True)
# print("df_info_unavailable_in_manual.shape:", df_info_unavailable_in_manual.shape)
# df_info_unavailable_in_policy = df.loc[df["Q2_A3_policy"] == 0].copy()[columns_to_keep].reset_index(drop=True)
# print("df_info_unavailable_in_policy.shape:", df_info_unavailable_in_policy.shape)
# df_info_unavailable_in_either_manual_or_policy = df.loc[(df["Q2_A3_manual"] == 0) & (df["Q2_A3_policy"] == 0)].copy()[columns_to_keep].reset_index(drop=True)
# print("df_info_unavailable_in_either_manual_or_policy.shape:", df_info_unavailable_in_either_manual_or_policy.shape)


# %% Notebook cell 1
def balanced_accuracy(gt, preds):
    # get all classes that appear in GT, Only GT classes matter for recall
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

from plotly.subplots import make_subplots

fig = make_subplots(
    # rows=2, cols=2,
    rows=4, cols=1,
    shared_xaxes=True,
    shared_yaxes=True,
    subplot_titles=(
        "(a) Cases Filtered by Info-Available <i>Single</i>-Document Ground Truth", "(b) Cases Filtered by Info-<b>Un</b>available <i>Single</i>-Document Ground Truth",
        "(c) Cases Filtered by Info-Available <i>Combined</i> Ground Truth", "(d) Cases Filtered by Info-<b>Un</b>available <i>Combined</i> Ground Truth"),
    # subplot_titles=("Comparison between the accuracies of the cases that the LLMs are given an info-available single document vs. the same set of cases but LLMs are given no-context.", "Comparison between the accuracies of the cases that the LLMs are given an info-unavailable single document vs. the same set of cases but LLMs are given no-context.", "Comparison between the accuracies of the cases that the LLMs are given an info-available combined document vs. the same set of cases but LLMs are given no-context.", "Comparison between the accuracies of the cases that the LLMs are given an info-unavailable combined document vs. the same set of cases but LLMs are given no-context."),
    vertical_spacing=0.04,  # adjust the vertical space between rows (default is 0.3)
    # horizontal_spacing=0.2  # adjust the horizontal space between columns (default is 0.2)
)


# %% Notebook cell 2
# The input document is single document, and information available in either manual or policy vs. no context
    # df_info_available_in_manual, columns 'manuals_3way_wholedoc_temp0_'; and df_info_available_in_policy, columns 'policies_3way_wholedoc_temp0_'

from collections import defaultdict


dict_gt = defaultdict(lambda: defaultdict(dict))

dict_preds_info_available_in_single_doc = defaultdict(lambda: defaultdict(dict))
dict_preds_info_available_in_single_doc_nocontext = defaultdict(lambda: defaultdict(dict))
dict_gt_combined = defaultdict(lambda: defaultdict(dict))

dict_balanced_accuracies_info_available_in_single_doc = defaultdict(lambda: defaultdict(dict))    
dict_balanced_accuracies_info_available_in_single_doc_nocontext = defaultdict(lambda: defaultdict(dict))  

# get unique devices
device_col = df_info_available_in_manual.columns[0]
list_devices = df_info_available_in_manual[device_col].unique().tolist()
# print("device_col:", device_col)
# device_col: device

if len(list_devices) != 14:
    print(f"Warning: expected 14 names but found {len(list_devices)}")
else:
    print(f"OK: {len(list_devices)} unique names found.")
    # print(list_devices)

# print("Devices:", devices.tolist())
# ['amazon', 'apple', 'aqara', 'arlo', 'blink', 'bose', 'denon', 'eufy', 'eve', 'google', 'kasa', 'tapo', 'treatlife', 'yale']

list_model_names_by_brand = ['llama318b', 'llama3211b', 'llama4maverick', 'gemini2flash', 'gemini25flash', 'claude3haiku', 'deepseekv3', 'gpt4omini', 'gpt5mini', 'gpt5']



for model_name in list_model_names_by_brand:
    for device_name, group in df_info_available_in_manual.groupby(device_col):
        # group rows by device names
        dict_preds_info_available_in_single_doc[model_name][device_name]["manual"] = group[f"manuals_3way_wholedoc_temp0_{model_name}"].tolist()
        dict_gt["info_available_in_single_doc"][device_name]["manual"] = group["GT_3way_manual"].tolist()

    for device_name, group in df_info_available_in_policy.groupby(device_col):
        # group rows by device names
        dict_preds_info_available_in_single_doc[model_name][device_name]["policy"] = group[f"policies_3way_wholedoc_temp0_{model_name}"].tolist()
        dict_gt["info_available_in_single_doc"][device_name]["policy"] = group["GT_3way_policy"].tolist()

        # if len(dict_preds_info_available_in_single_doc[model_name][device_name]["manual"]) == len(dict_gt["info_available_in_single_doc"][device_name]["manual"]) and len(dict_preds_info_available_in_single_doc[model_name][device_name]["policy"]) == len(dict_gt["info_available_in_single_doc"][device_name]["policy"]):
        #     continue
        # else:
        #     print("wrong length!")

    for device_name, group in df_info_available_in_either_manual_or_policy.groupby(device_col):

        dict_preds_info_available_in_single_doc_nocontext[model_name][device_name] = group[f"{model_name}_3way_nocontext_new"].tolist()
        dict_gt_combined["info_available_in_single_doc"][model_name][device_name] = group[f'GT_3way_combined'].tolist()

if len(dict_preds_info_available_in_single_doc[model_name][device_name]["manual"]) == len(dict_gt["info_available_in_single_doc"][device_name]["manual"]) and len(dict_preds_info_available_in_single_doc[model_name][device_name]["policy"]) == len(dict_gt["info_available_in_single_doc"][device_name]["policy"]):
    # continue
    next
else:
    print("wrong length!")

# print(dict_preds_info_available_in_single_doc.keys())
# print(dict_preds_info_available_in_single_doc)
# print(dict_preds_info_available_in_single_doc["llama4maverick"].keys())
# print(dict_gt["info_available_in_single_doc"].keys())


for model_name in list_model_names_by_brand:
    for device_name in list_devices:
        dict_balanced_accuracies_info_available_in_single_doc[model_name][device_name]["manual"] = balanced_accuracy(dict_gt['info_available_in_single_doc'][device_name]["manual"], dict_preds_info_available_in_single_doc[model_name][device_name]["manual"])

        dict_balanced_accuracies_info_available_in_single_doc[model_name][device_name]["policy"] = balanced_accuracy(dict_gt['info_available_in_single_doc'][device_name]["policy"], dict_preds_info_available_in_single_doc[model_name][device_name]["policy"])
        
        dict_balanced_accuracies_info_available_in_single_doc_nocontext[model_name][device_name] = balanced_accuracy(dict_gt_combined["info_available_in_single_doc"][model_name][device_name], dict_preds_info_available_in_single_doc_nocontext[model_name][device_name])

# sanity check
for model_name in dict_balanced_accuracies_info_available_in_single_doc.keys():
    if len(dict_balanced_accuracies_info_available_in_single_doc[model_name]) != 14:
        print("wrong number")

    for device_name in dict_balanced_accuracies_info_available_in_single_doc[model_name].keys():

        if len(dict_balanced_accuracies_info_available_in_single_doc[model_name][device_name]) != 2:
            print(f"warning number missing")
        
        if type(dict_balanced_accuracies_info_available_in_single_doc[model_name][device_name]["manual"]) != float or type(dict_balanced_accuracies_info_available_in_single_doc[model_name][device_name]["policy"]) != float:
            print(f"Warning: {model_name} on {device_name} has no balanced accuracy for both manual and policy.")


# print(len(dict_balanced_accuracies_info_available_in_single_doc["gpt5"].values()))
# print(dict_balanced_accuracies_info_available_in_single_doc["gpt5"].values())
# xt = []
# xt2 = []
# for device_name in dict_balanced_accuracies_info_available_in_single_doc["gpt5"].keys():
#     xt.append(dict_balanced_accuracies_info_available_in_single_doc["gpt5"][device_name]["manual"])
#     xt2.append(dict_balanced_accuracies_info_available_in_single_doc["gpt5"][device_name]["policy"])
# print(xt)
# print(xt2)


# print(len(dict_balanced_accuracies_info_available_in_single_doc_nocontext["gpt5"].values()))

# print(dict_balanced_accuracies_info_available_in_single_doc_nocontext[model_name].values())

# df_info_unavailable_in_either_manual_or_policy

# For each LLM: there are 14 data points in its box
x = ['LLMs with Context'] * 28 + ['LLMs with No Context'] * 14

model_specs = [
    {"name": "Llama 3.1 8b", "key": "llama318b", "offset": "A"}, #, "color": "#3D9970"},
    {"name": "Llama 3.2 11b", "key": "llama3211b", "offset": "B"},
    {"name": "Llama 4 Maverick", "key": "llama4maverick", "offset": "J"},
    {"name": "Gemini 2.0 Flash", "key": "gemini2flash", "offset": "D"},
    {"name": "Gemini 2.5 Flash", "key": "gemini25flash", "offset": "G"},
    {"name": "Claude 3 Haiku", "key": "claude3haiku", "offset": "E"},
    {"name": "DeepSeek V3", "key": "deepseekv3", "offset": "F"},
    {"name": "GPT-4o mini", "key": "gpt4omini", "offset": "C"},#, "color": "#FF851B"},
    {"name": "GPT 5 mini", "key": "gpt5mini", "offset": "H"},
    {"name": "GPT 5", "key": "gpt5", "offset": "I"},
]

def gather_balanced_accuracy(model_name: str) -> list[float]:
    x1 = []
    x2 = []
    for device_name in list_devices:
        x1.append(dict_balanced_accuracies_info_available_in_single_doc[model_name][device_name]["manual"])
        x2.append(dict_balanced_accuracies_info_available_in_single_doc[model_name][device_name]["policy"])
    
    return (
        x1 + x2 + list(dict_balanced_accuracies_info_available_in_single_doc_nocontext[model_name].values())
    )

if len(x) != 42:
    print("Wrong Length of x")

for spec in model_specs:
    trace_kwargs = {
        "y": gather_balanced_accuracy(spec["key"]),
        "x": x,
        "name": spec["name"],
        "offsetgroup": spec["offset"],
        "showlegend": True,
    }
    # if spec.get("color"):
    #     trace_kwargs["marker"] = {"color": spec["color"]}
    fig.add_trace(go.Box(**trace_kwargs),
                  row=1, col=1)


# %% Notebook cell 3
# The input document is single document, and information unavailable in either manual or policy vs. no context
    # df_info_unavailable_in_manual, columns 'manuals_3way_wholedoc_temp0_'; and df_info_unavailable_in_policy, columns 'policies_3way_wholedoc_temp0_'

dict_preds_info_unavailable_in_single_doc = defaultdict(lambda: defaultdict(dict))
dict_preds_info_unavailable_in_single_doc_nocontext = defaultdict(lambda: defaultdict(dict))
dict_gt_combined = defaultdict(lambda: defaultdict(dict))

dict_balanced_accuracies_info_unavailable_in_single_doc = defaultdict(lambda: defaultdict(dict))    
dict_balanced_accuracies_info_unavailable_in_single_doc_nocontext = defaultdict(lambda: defaultdict(dict))  
# get unique devices
device_col = df_info_unavailable_in_manual.columns[0]
list_devices = df_info_unavailable_in_manual[device_col].unique().tolist()
# print("device_col:", device_col)
# device_col: device

if len(list_devices) != 14:
    print(f"Warning: expected 14 names but found {len(list_devices)}")
else:
    print(f"OK: {len(list_devices)} unique names found.")
    # print(list_devices)

# print("Devices:", devices.tolist())
# ['amazon', 'apple', 'aqara', 'arlo', 'blink', 'bose', 'denon', 'eufy', 'eve', 'google', 'kasa', 'tapo', 'treatlife', 'yale']

list_model_names_by_brand = ['llama318b', 'llama3211b', 'llama4maverick', 'gemini2flash', 'gemini25flash', 'claude3haiku', 'deepseekv3', 'gpt4omini', 'gpt5mini', 'gpt5']




for model_name in list_model_names_by_brand:
    for device_name, group in df_info_unavailable_in_manual.groupby(device_col):
        # group rows by device names
        dict_preds_info_unavailable_in_single_doc[model_name][device_name]['manual'] = group[f"manuals_3way_wholedoc_temp0_{model_name}"].tolist()
        dict_gt["info_unavailable_in_single_doc"][device_name]['manual'] = group["GT_3way_manual"].tolist()

    for device_name, group in df_info_unavailable_in_policy.groupby(device_col):
        # group rows by device names
        dict_preds_info_unavailable_in_single_doc[model_name][device_name]['policy'] = group[f"policies_3way_wholedoc_temp0_{model_name}"].tolist()
        dict_gt["info_unavailable_in_single_doc"][device_name]['policy'] = group["GT_3way_policy"].tolist()
        
        # if len(dict_preds_info_unavailable_in_single_doc[model_name][device_name]['manual']) == len(dict_gt["info_unavailable_in_single_doc"][device_name]['manual']) and len(dict_preds_info_unavailable_in_single_doc[model_name][device_name]['policy']) == len(dict_gt["info_unavailable_in_single_doc"][device_name]['policy']):
        #     # print("check")
        #     continue
        # else:
        #     print("wrong")

    for device_name, group in df_info_unavailable_in_either_manual_or_policy.groupby(device_col):

        dict_preds_info_unavailable_in_single_doc_nocontext[model_name][device_name] = group[f"{model_name}_3way_nocontext_new"].tolist()
        dict_gt_combined["info_unavailable_in_single_doc"][model_name][device_name] = group[f'GT_3way_combined'].tolist()
# print(dict_preds_info_available_in_single_doc.keys())
# print(dict_preds_info_available_in_single_doc["llama4maverick"].keys())
# print(dict_gt["info_available_in_single_doc"].keys())


for model_name in list_model_names_by_brand:
    for device_name in list_devices:
        dict_balanced_accuracies_info_unavailable_in_single_doc[model_name][device_name]['manual'] = balanced_accuracy(dict_gt['info_unavailable_in_single_doc'][device_name]['manual'], dict_preds_info_unavailable_in_single_doc[model_name][device_name]['manual'])
        
        dict_balanced_accuracies_info_unavailable_in_single_doc[model_name][device_name]['policy'] = balanced_accuracy(dict_gt['info_unavailable_in_single_doc'][device_name]['policy'], dict_preds_info_unavailable_in_single_doc[model_name][device_name]['policy'])
        
        dict_balanced_accuracies_info_unavailable_in_single_doc_nocontext[model_name][device_name] = balanced_accuracy(dict_gt_combined["info_unavailable_in_single_doc"][model_name][device_name], dict_preds_info_unavailable_in_single_doc_nocontext[model_name][device_name])

# print(dict_balanced_accuracies_info_unavailable_in_single_doc["gpt5"].values())
# print(dict_balanced_accuracies_info_unavailable_in_single_doc_nocontext["gpt5"].values())


# sanity check
for model_name in dict_balanced_accuracies_info_unavailable_in_single_doc.keys():
    if len(dict_balanced_accuracies_info_unavailable_in_single_doc[model_name]) != 14:
        print("wrong number")

    for device_name in dict_balanced_accuracies_info_unavailable_in_single_doc[model_name].keys():
        if len(dict_balanced_accuracies_info_available_in_single_doc[model_name][device_name]) != 2:
            print(f"warning number missing")
        
        if type(dict_balanced_accuracies_info_unavailable_in_single_doc[model_name][device_name]["manual"]) != float or type(dict_balanced_accuracies_info_unavailable_in_single_doc[model_name][device_name]["policy"]) != float:
            print(f"Warning: {model_name} on {device_name} has no balanced accuracy for both manual and policy.")


x = ['LLMs with Context'] * 28 + ['LLMs with No Context'] * 14

# list_model_names_by_brand = ['llama318b', 'llama3211b', 'llama4maverick', 'gemini2flash', 'gemini25flash', 'claude3haiku', 'deepseekv3', 'gpt4omini', 'gpt5mini', 'gpt5']


def gather_balanced_accuracy(model_name: str) -> list[float]:
    x1 = []
    x2 = []
    for device_name in list_devices:
        x1.append(dict_balanced_accuracies_info_unavailable_in_single_doc[model_name][device_name]["manual"])
        x2.append(dict_balanced_accuracies_info_unavailable_in_single_doc[model_name][device_name]["policy"])
    
    return (
        x1 + x2 + list(dict_balanced_accuracies_info_unavailable_in_single_doc_nocontext[model_name].values())
    )

if len(x) != 42:
    print("Wrong Length of x")

for spec in model_specs:
    trace_kwargs = {
        "y": gather_balanced_accuracy(spec["key"]),
        "x": x,
        "name": spec["name"],
        "offsetgroup": spec["offset"],
        "showlegend": False,
    }
    if spec.get("color"):
        trace_kwargs["marker"] = {"color": spec["color"]}
    fig.add_trace(go.Box(**trace_kwargs),
                #   row=1, col=2
                row=2, col=1
                  )


# %% Notebook cell 4
# The input document is combined document, and information available vs. no context
    # df_info_available_in_either_manual_or_policy, columns 'combined_3way_wholedoc_temp0_'

dict_preds_info_available_in_combined_doc = defaultdict(dict)
dict_preds_info_available_in_combined_doc_nocontext = defaultdict(dict)
dict_gt_combined = defaultdict(lambda: defaultdict(dict))

dict_balanced_accuracies_info_available_in_combined_doc = defaultdict(dict)    
dict_balanced_accuracies_info_available_in_combined_doc_nocontext = defaultdict(dict)  

# get unique devices
device_col = df_info_available_in_either_manual_or_policy.columns[0]
list_devices = df_info_available_in_either_manual_or_policy[device_col].unique().tolist()
# print("device_col:", device_col)
# device_col: device

if len(list_devices) != 14:
    print(f"Warning: expected 14 names but found {len(list_devices)}")
else:
    print(f"OK: {len(list_devices)} unique names found.")
    # print(list_devices)

# print("Devices:", devices.tolist())
# ['amazon', 'apple', 'aqara', 'arlo', 'blink', 'bose', 'denon', 'eufy', 'eve', 'google', 'kasa', 'tapo', 'treatlife', 'yale']

list_model_names_by_brand = ['llama318b', 'llama3211b', 'llama4maverick', 'gemini2flash', 'gemini25flash', 'claude3haiku', 'deepseekv3', 'gpt4omini', 'gpt5mini', 'gpt5']




for model_name in list_model_names_by_brand:
    for device_name, group in df_info_available_in_either_manual_or_policy.groupby(device_col):
        # group rows by device names

        dict_preds_info_available_in_combined_doc[model_name][device_name] = group[f"combined_3way_wholedoc_temp0_{model_name}"].tolist()
        dict_gt["info_available_in_combined_doc"][device_name] = group["GT_3way_combined"].tolist()

        # For no context cases

        dict_preds_info_available_in_combined_doc_nocontext[model_name][device_name] = group[f"{model_name}_3way_nocontext_new"].tolist()
        dict_gt_combined["info_available_in_combined_doc"][model_name][device_name] = group[f'GT_3way_combined'].tolist()


for model_name in list_model_names_by_brand:
    for device_name in list_devices:
        dict_balanced_accuracies_info_available_in_combined_doc[model_name][device_name] = balanced_accuracy(dict_gt['info_available_in_combined_doc'][device_name], dict_preds_info_available_in_combined_doc[model_name][device_name])
        
        dict_balanced_accuracies_info_available_in_combined_doc_nocontext[model_name][device_name] = balanced_accuracy(dict_gt_combined["info_available_in_combined_doc"][model_name][device_name], dict_preds_info_available_in_combined_doc_nocontext[model_name][device_name])

print(dict_balanced_accuracies_info_available_in_combined_doc["gpt5"].values())
print(dict_balanced_accuracies_info_available_in_combined_doc_nocontext["gpt5"].values())

x = ['LLMs with Context'] * 14 + ['LLMs with No Context'] * 14

# list_model_names_by_brand = ['llama318b', 'llama3211b', 'llama4maverick', 'gemini2flash', 'gemini25flash', 'claude3haiku', 'deepseekv3', 'gpt4omini', 'gpt5mini', 'gpt5']


def gather_balanced_accuracy(model_key: str) -> list[float]:
    return (
        list(dict_balanced_accuracies_info_available_in_combined_doc[model_key].values())
        + list(dict_balanced_accuracies_info_available_in_combined_doc_nocontext[model_key].values())
    )


for spec in model_specs:
    trace_kwargs = {
        "y": gather_balanced_accuracy(spec["key"]),
        "x": x,
        "name": spec["name"],
        "offsetgroup": spec["offset"],
        "showlegend": False,
    }
    if spec.get("color"):
        trace_kwargs["marker"] = {"color": spec["color"]}
    fig.add_trace(go.Box(**trace_kwargs),
                #   row=2, col=1
                row=3, col=1
                  )


# %% Notebook cell 5
# The input document is combined document, and information unavailable vs. no context
    # df_info_unavailable_in_either_manual_or_policy, columns 'combined_3way_wholedoc_temp0_'

dict_preds_info_unavailable_in_combined_doc = defaultdict(dict)
dict_preds_info_unavailable_in_combined_doc_nocontext = defaultdict(dict)
dict_gt_combined = defaultdict(lambda: defaultdict(dict))

dict_balanced_accuracies_info_unavailable_in_combined_doc = defaultdict(dict)    
dict_balanced_accuracies_info_unavailable_in_combined_doc_nocontext = defaultdict(dict)  

# get unique devices
device_col = df_info_unavailable_in_either_manual_or_policy.columns[0]
list_devices = df_info_unavailable_in_either_manual_or_policy[device_col].unique().tolist()
# print("device_col:", device_col)
# device_col: device

if len(list_devices) != 14:
    print(f"Warning: expected 14 names but found {len(list_devices)}")
else:
    print(f"OK: {len(list_devices)} unique names found.")
    # print(list_devices)

# print("Devices:", devices.tolist())
# ['amazon', 'apple', 'aqara', 'arlo', 'blink', 'bose', 'denon', 'eufy', 'eve', 'google', 'kasa', 'tapo', 'treatlife', 'yale']

list_model_names_by_brand = ['llama318b', 'llama3211b', 'llama4maverick', 'gemini2flash', 'gemini25flash', 'claude3haiku', 'deepseekv3', 'gpt4omini', 'gpt5mini', 'gpt5']



for model_name in list_model_names_by_brand:
    for device_name, group in df_info_unavailable_in_either_manual_or_policy.groupby(device_col):
        # group rows by device names

        dict_preds_info_unavailable_in_combined_doc[model_name][device_name] = group[f"combined_3way_wholedoc_temp0_{model_name}"].tolist()
        dict_gt["info_unavailable_in_combined_doc"][device_name] = group["GT_3way_combined"].tolist()

        # For no context cases

        dict_preds_info_unavailable_in_combined_doc_nocontext[model_name][device_name] = group[f"{model_name}_3way_nocontext_new"].tolist()
        dict_gt_combined["info_unavailable_in_combined_doc"][model_name][device_name] = group[f'GT_3way_combined'].tolist()

for model_name in list_model_names_by_brand:
    for device_name in list_devices:
        dict_balanced_accuracies_info_unavailable_in_combined_doc[model_name][device_name] = balanced_accuracy(dict_gt['info_unavailable_in_combined_doc'][device_name], dict_preds_info_unavailable_in_combined_doc[model_name][device_name])
        
        dict_balanced_accuracies_info_unavailable_in_combined_doc_nocontext[model_name][device_name] = balanced_accuracy(dict_gt_combined["info_unavailable_in_combined_doc"][model_name][device_name], dict_preds_info_unavailable_in_combined_doc_nocontext[model_name][device_name])

print(dict_balanced_accuracies_info_unavailable_in_combined_doc["gpt5"].values())
print(dict_balanced_accuracies_info_unavailable_in_combined_doc_nocontext["gpt5"].values())


x = ['LLMs with Context'] * 14 + ['LLMs with No Context'] * 14

# list_model_names_by_brand = ['llama318b', 'llama3211b', 'llama4maverick', 'gemini2flash', 'gemini25flash', 'claude3haiku', 'deepseekv3', 'gpt4omini', 'gpt5mini', 'gpt5']


def gather_balanced_accuracy(model_key: str) -> list[float]:
    return (
        list(dict_balanced_accuracies_info_unavailable_in_combined_doc[model_key].values())
        + list(dict_balanced_accuracies_info_unavailable_in_combined_doc_nocontext[model_key].values())
    )

for spec in model_specs:
    trace_kwargs = {
        "y": gather_balanced_accuracy(spec["key"]),
        "x": x,
        "name": spec["name"],
        "offsetgroup": spec["offset"],
        "showlegend": False,
    }
    if spec.get("color"):
        trace_kwargs["marker"] = {"color": spec["color"]}
    fig.add_trace(go.Box(**trace_kwargs),
                  row=4, col=1
                  )


# %% Notebook cell 6
# for i in range(1, 5):
    # fig.update_yaxes(title_text="", row=i, col=1)

fig.update_layout(
    boxmode="group",
    # height=720,
    # width=1510,
    height=1100,
    width=780,
    boxgroupgap=0.2,
    boxgap=0.16,
    legend_title="LLMs",
    template="plotly_white",
    colorway= px.colors.qualitative.D3,
    # title = "Policy-Only, i.e., the EQs when there is available information from the privacy policies.",
    yaxis={"title": {"text": "Balanced Acc"}},
    yaxis2={"title": {"text": "Balanced Acc"}},
    yaxis3={"title": {"text": "Balanced Acc"}},
    yaxis4={"title": {"text": "Balanced Acc"}},

    legend={
        "font": {"size": 17},
        "orientation": "h",
        "entrywidth": 160,
        "yanchor": "bottom",
        "y": 1.05,
        "xanchor": "right",
        "x": 0.9,
    },
    # legend={
    #     "font": {"size": 17},
    #     "orientation": "h",
    #     "entrywidth": 150,
    #     "yanchor": "bottom",
    #     "y": 1.05,
    #     "xanchor": "right",
    #     "x": 0.9,
    # },
    margin={"l": 0, "r": 0, "t": 50, "b": 40},
    font={"size": 18},
    # annotations=list(fig.layout.annotations) 
    # + [
        # dict(
        #     text="Balanced Accuracy",
        #     x=-0.07,
        #     y=0.4,
        #     xref="paper",
        #     yref="paper",
        #     showarrow=False,
        #     textangle=-90,
        #     font=dict(size=21)
        # )
    # ]
)
# for i, annotation in enumerate(fig.layout.annotations):
    # Adjust the y-position to place the title below the subplot
    # A y value of -0.2 (or similar) will move it below the x-axis
    # annotation.update(y=0.5, yref="paper") # Adjust y and yref as needed


fig.update_yaxes(
    range=[0, 1.005],
    showline=True,
    linecolor="#e8eef7",
    showgrid=True,
    ticks="outside",
    tickcolor="#e8eef7",
    tickfont_size=19,
    # title_text=("Balanced Accuracy", col==1),
)
fig.update_xaxes(
    showline=True,
    linecolor="#e8eef7",
    showgrid=False,
    ticks="outside",
    tickcolor="#e8eef7",
    tickfont_size=22,
    tickvals=['LLMs with Context', 'LLMs with No Context'],
    ticktext=['LLMs with Context', 'LLMs with <b>No</b> Context'],
)
fig.update_annotations(font=dict(size=20))


# %% Notebook cell 8
import copy

# Palettes lifted from variant A of overall_eval/all_eqs_boxplot.ipynb.
#
# Canonical model names are "DeepSeek V3", "GPT-5 mini" and "GPT-5". `model_specs` above still
# spells the last two "GPT 5 mini" and "GPT 5", so the copies are relabelled on the way through
# rather than editing the cells above. The palettes below are keyed by the canonical names.
DISPLAY_NAME = {
    'GPT 5 mini': 'GPT-5 mini',
    'GPT 5':      'GPT-5',
}
#                          fill       outline
PALETTE_OKABE = {   # palette 1: saturated Okabe-Ito
    'Llama 3.1 8b':     ('#9ED2F0', '#2E6E92'),
    'Llama 3.2 11b':    ('#56B4E9', '#1B6E9C'),
    'Llama 4 Maverick': ('#0072B2', '#00466E'),
    'Gemini 2.0 Flash': ('#F2C75C', '#A87C10'),
    'Gemini 2.5 Flash': ('#E69F00', '#8F6400'),
    'Claude 3 Haiku':   ('#D55E00', '#8A3D00'),
    'DeepSeek V3':      ('#CC79A7', '#8C4A72'),
    'GPT-4o mini':      ('#8FDCC4', '#2E8A72'),
    'GPT-5 mini':       ('#009E73', '#00614A'),
    'GPT-5':            ('#00614A', '#00301F'),
}

PALETTE_MATTE = {   # palette 2: matte, desaturated and luminance-spaced
    'Llama 3.1 8b':     ('#B9C9DB', '#264569'),   # pale slate blue
    'Llama 3.2 11b':    ('#7092B8', '#1A324C'),   # steel blue
    'Llama 4 Maverick': ('#365885', '#0D1E34'),   # deep slate blue
    'Gemini 2.0 Flash': ('#E1D5B6', '#584615'),   # pale sand
    'Gemini 2.5 Flash': ('#BB9A57', '#443311'),   # muted ochre
    'Claude 3 Haiku':   ('#9C5A3D', '#3C1C0D'),   # terracotta
    'DeepSeek V3':      ('#7C6AB5', '#2C1D57'),   # muted indigo
    'GPT-4o mini':      ('#92C1B0', '#1D4537'),   # sage
    'GPT-5 mini':       ('#428C7D', '#0F312A'),   # muted teal
    'GPT-5':            ('#204F46', '#071B17'),   # deep pine
}


# Paul Tol "muted" qualitative colorset, https://tol-colors.readthedocs.io/, arranged into
# vendor families like the two palettes above: one hue per vendor, lightness ramp inside it.
#
# Tol's muted scheme cannot do this on its own. It has no three blues and no three greens, so
# two slots come from outside it:
#   Llama 3.2 11b  #4477AA  blue from Tol's *bright* scheme, sitting between muted cyan and indigo
#   GPT-4o mini    #92D4C9  a tint of muted teal at greyscale luminance 0.78
# The other eight are muted as published, and nothing falls through to Tol's bad-data pale_grey.
#
# DeepSeek V3 is wine rather than purple: purple #AA4499 keeps too much blue and lands 10.6 from
# Llama 3.2 11b under protanopia, where wine measures 15.8 at its worst.
PALETTE_TOL_MUTED = {
    'Llama 3.1 8b':     ('#88CCEE', '#0B6592'),   # muted cyan
    'Llama 3.2 11b':    ('#4477AA', '#19324B'),   # bright blue
    'Llama 4 Maverick': ('#332288', '#130B3C'),   # muted indigo
    'Gemini 2.0 Flash': ('#DDCC77', '#796816'),   # muted sand
    'Gemini 2.5 Flash': ('#999933', '#434312'),   # muted olive
    'Claude 3 Haiku':   ('#CC6677', '#651B28'),   # muted rose
    'DeepSeek V3':      ('#882255', '#3C0B24'),   # muted wine
    'GPT-4o mini':      ('#92D4C9', '#267164'),   # teal tint
    'GPT-5 mini':       ('#44AA99', '#194B42'),   # muted teal
    'GPT-5':            ('#117733', '#043514'),   # muted green
}


def restyle(source_fig, palette):
    """Copy `source_fig`, apply the canonical names, and recolour every box.

    Leaves the original figure untouched.

    The layout still carries colorway=px.colors.qualitative.D3 from the cell above, but it has
    no effect here because fillcolor / line / marker are set explicitly on every trace.
    """
    out = copy.deepcopy(source_fig)
    missing = sorted({DISPLAY_NAME.get(tr.name, tr.name) for tr in out.data} - set(palette))
    if missing:
        raise KeyError(f"no colour defined for: {missing}")
    for tr in out.data:
        tr.name = DISPLAY_NAME.get(tr.name, tr.name)
        fill, edge = palette[tr.name]
        tr.fillcolor = fill
        tr.line = {"color": edge, "width": 1.4}
        tr.marker = {"color": edge, "size": 4}
    return out


fig_okabe = restyle(fig, PALETTE_OKABE)
fig_matte = restyle(fig, PALETTE_MATTE)
fig_tol   = restyle(fig, PALETTE_TOL_MUTED)


# Uncomment whichever wins. Kept commented so re-running the notebook cannot overwrite
# the PDF that the save cell above produces.
from datetime import datetime
ts = datetime.now().strftime("%Y%m%d%H%M")


# %% Layout of Figure 4 in the paper (from code_new/revision_2026nov/e8/fig4_info_availability_candidate_src.py)
fig = fig_matte
TITLES = ["(a) Info-<b>available</b> cases, single document", "(b) Info-<b>unavailable</b> cases, single document",
          "(c) Info-<b>available</b> cases, <i>Combined</i>", "(d) Info-<b>unavailable</b> cases, <i>Combined</i>"]
assert len(fig.layout.annotations) == 4
for a, t in zip(fig.layout.annotations, TITLES):
    a.text = t
for tr in fig.data:
    tr.name = tr.name.replace(" 8b", " 8B").replace(" 11b", " 11B")
fig.update_layout(height=925, width=780,
                  legend=dict(font=dict(size=14.5), orientation="h", entrywidth=122, yanchor="bottom", y=1.03,
                              xanchor="left", x=0.0, title=dict(text="")),
                  margin=dict(l=0, r=0, t=10, b=30))
fig.update_yaxes(title=dict(text="Balanced accuracy", font=dict(size=17)), tickfont_size=17)
rc.save_fig(fig, OUT / "figure4_info_availability.pdf", scale=2)
rc.save_fig(fig, OUT / "figure4_info_availability.png", scale=2)
