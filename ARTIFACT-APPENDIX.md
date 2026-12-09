# Artifact Appendix

Paper title: **Not yet ready for prime time: LLMs struggle to answer IoT privacy questions**

Requested Badge(s):
  - [x] **Available**
  - [x] **Functional**
  - [x] **Reproduced**

## Description

This artifact accompanies the paper "Not yet ready for prime time: LLMs struggle to answer IoT privacy questions" (Proceedings on Privacy Enhancing Technologies, 2027, issue 2).
The paper evaluates how well 10 large language models (LLMs) answer 115 privacy and security questions (Essential Questions, EQs) about 14 smart-home devices when they receive the device's privacy policy, its user manual, both documents, or no document.

The artifact contains the human-labeled ground-truth dataset, all LLM answers used in the paper, the code that queried the LLMs, and the analysis code that reproduces the paper's tables and data figures and compares the tables and selected values with the paper.
The README describes the released files.

### Security/Privacy Issues and Ethical Concerns

The evaluation makes no network calls and needs no credentials.
The data contain no personal information.
Annotators are identified only by their role, and the LLM answers concern public product documents.
The Institutional Review Board of the authors' institution reviewed the annotation study and determined it to be exempt.
We paid the student annotators US$18 per hour and the independent expert US$22 per hour.

The user manuals and privacy policies are third-party copyrighted documents, so the artifact does not include them.
In the released free text (LLM replies, annotator notes, and audit explanations), passages copied from the converted documents are replaced with "[document text removed]", and the audit files give quote counts instead of quote text.

## Basic Requirements

### Hardware Requirements

A laptop or desktop computer with 4 GB of free memory is sufficient; no GPU is needed.
We tested the artifact on an Apple M2 Pro laptop with 16 GB of memory and on GitHub Actions Linux machines (amd64).

### Software Requirements

The artifact needs either Docker (tested with Docker Engine 29.5 on macOS and Ubuntu 24.04) or a Unix shell with `bash` and `curl`.
Without Docker, `setup.sh` installs uv 0.11.21, which installs Python 3.12.6 and the exact package versions in `uv.lock`.
The main packages are numpy 2.3.5, pandas 2.3.3, scipy 1.16.3, statsmodels 0.14.5, scikit-learn 1.7.2, plotly 6.4.0, and kaleido 1.2.0, and JupyterLab for the walkthrough notebook.
Kaleido writes the figures with Chrome or Chromium.
The Docker image contains Chromium, and `setup.sh` downloads Chrome for Testing only if no Chrome or Chromium is installed.
All data are in the repository; no model or API key is needed.

### Estimated Time and Storage Consumption

| Step | Time | Storage |
|---|---|---|
| Repository | | 25 MB |
| Docker image build, or `setup.sh` | 2 to 5 min | 2.9 GB (image), or 0.4 GB (`.venv/`; 0.7 GB if Chrome is downloaded) |
| Experiment 1 (query pipeline) | under 1 min | 1 MB |
| Experiment 2 (all results) | 5 to 10 min | 50 MB |

## Environment

### Accessibility

The artifact is available at https://github.com/chixiangw/llm-smart-home-privacy-qa (branch `main`).
The code is licensed under the PolyForm Noncommercial License 1.0.0 (`LICENSE`), and the data under CC BY-NC 4.0 (`LICENSE-DATA`).

### Set Up the Environment

```bash
git clone https://github.com/chixiangw/llm-smart-home-privacy-qa.git
cd llm-smart-home-privacy-qa
```

With Docker:

```bash
docker build -t iotqa .
```

Without Docker (installs uv if it is missing, creates the environment in `.venv/`, and runs `test.sh`):

```bash
./setup.sh
```

### Testing the Environment

```bash
docker run --rm iotqa ./test.sh    # with Docker
./test.sh                          # without Docker
```

The test prints the package versions and ends with:

```
Data: 1610 cases, 14 devices, 115 questions, 64400 LLM answers
Median balanced accuracy with the privacy policy as context: 0.742 (paper, Section 6.2: 0.742)
Figure written: outputs/check/test_figure.pdf
Environment OK
```

## Artifact Evaluation

### Main Results and Claims

#### Main Result 1: Ground-truth dataset

For each document, the ground truth labels 1,610 device-question pairs, and most labels are "Unknown" because the documents do not address most questions (Section 4.6, Tables 1 and 5, Figures 7, 8, and 10).
The two annotators agreed moderately (Cohen's κ = 0.47 on Field1), and an independent expert agreed with the ground truth on 95 of 100 sampled cases (Sections 4.6.4 and 4.6.5).

#### Main Result 2: Context documents (Findings 1 and 2)

Each context condition improves balanced accuracy significantly over No Context.
The privacy policy gives the highest median accuracy (0.742), and the combined documents are significantly worse than the policy alone (Section 6.2, Figures 3 and 9, Tables 2, 7, and 8).

#### Main Result 3: Information availability (Finding 3)

When the document does not address a question, providing it still improves accuracy over No Context for 9 of 10 LLMs (Section 6.3, Figure 4, Tables 9 and 10).

#### Main Result 4: Question categories (Finding 4)

The privacy policy gives higher accuracy for legal and administrative categories, and the user manual for device-specific categories (Section 6.4, Figure 5, Tables 11 and 12).

#### Main Result 5: Per-question document selection (Finding 5)

Choosing the context document for each question improves balanced accuracy for 9 of 10 LLMs with the leave-one-device-out method and for all 10 with the all-device method (Section 6.5, Table 3).

#### Main Result 6: Errors (Finding 6)

Most LLM errors are unsupported "Yes" or "No" answers, and errors are more frequent where the annotators disagreed.
In the audit of GPT-5 and GPT-5 mini, parametric-knowledge leakage is rare (Sections 7.1 to 7.3, Figure 6, Tables 13 to 17).

### Experiments

The notebook `walkthrough.ipynb` runs both experiments.
For each main result, it shows the reproduced tables, figures, and values next to the values in the paper.
The README explains how to open it locally, with Docker, or on Google Colab.

#### Experiment 1: Query pipeline

- Time: 1 human-minute + 1 compute-minute.

This experiment shows that the paper's query scripts run end to end without API keys.
`pipeline/query_llm.py` and `pipeline/query_llm_no_context.py` are the scripts that collected the LLM answers.
In these copies, the lines that call online LLMs are commented out (`[ARTIFACT-OFF]`), and a dummy model answers instead (`[ARTIFACT-DUMMY]`, `pipeline/dummy_model.py`).
The dummy model makes no network call and returns either replies written in advance (demo) or the replies that the real model gave (replay).

```bash
docker run --rm iotqa pipeline/demo/run_demo.sh               # or: pipeline/demo/run_demo.sh
docker run --rm iotqa python pipeline/test_query_replay.py    # or: .venv/bin/python pipeline/test_query_replay.py
```

The demo runs both scripts on a fictional device document (`pipeline/demo/demo_smart_plug.md`) with five EQs.
It prints the first prompt, the three replies and the final answer for each question, and ends with `Demo A: all final answers as expected.`
The replay test runs the query and aggregation functions of `query_llm.py` over all 48,300 with-context cases with the recorded replies.
It ends with `Replay test: 48300 cases; 0 differ from the released answers []`.
For No Context, only the reply counts were recorded, so these cases cannot be replayed.

#### Experiment 2: All results

- Time: 1 human-minute + 5 to 10 compute-minutes.

```bash
docker run --rm -v "$PWD/outputs:/artifact/outputs" iotqa ./reproduce.sh    # with Docker
./reproduce.sh                                                              # without Docker
```

`reproduce.sh` runs Experiment 1, then each analysis script in `analysis/`, and finally `analysis/compare_with_paper.py`.
The comparison checks each generated table against the paper's table (`expected/tables/`), including the significance marks, and checks selected values from other tables and from the text.
The run ends with `All checks passed.`, and `outputs/comparison_report.md` lists every check.
The figures are written to `outputs/` as PDF, PNG, and HTML files and are not compared automatically.
The PDF files are the figures of the paper, and the notebook shows the PNG files.
The HTML files are interactive versions; they load the Plotly library from the internet.
This experiment supports Main Results 1 to 6:

| Script in `analysis/` | Paper |
|---|---|
| `paper_tables.py` | Selected values of Tables 1, 2, 3, 9, 11, 15, and 16 and of the text |
| `dataset_gt_per_device.py`, `dataset_gt_per_category.py`, `dataset_eq_categories.py` | Figures 7, 8, and 10 |
| `annotator_agreement.py`, `expert_check.py` | Sections 4.6.4, 4.6.5, and 7.1 |
| `context_conditions_figure.py`, `context_conditions_tests.py`, `per_device.py` | Figures 3 and 9, Tables 2, 7, and 8 |
| `common_reference.py` | Section 6.2 |
| `info_availability_figure.py`, `empty_context.py`, `empty_context_all_llms.py` | Figure 4, Table 10, Section 6.3 |
| `category_heatmap.py` | Figure 5 |
| `document_selection.py`, `document_selection_table.py` | Table 3 |
| `error_types.py`, `error_types_lowest_eqs.py`, `error_types_tables.py`, `annotator_disagreement.py` | Tables 12 to 14, Section 7.1 |
| `gpt5_error_heatmap.py`, `audit_analysis.py` | Figure 6, Sections 7.2 and 7.3 |
| `appendix_tables.py` | Tables 5, 16, and 17 |
| `paper_text_values.py` | values in the text of Sections 4 to 7 |

## Limitations

The online LLM queries are not repeated.
They need paid API access, a full run is costly, and LLM replies are not deterministic.
The artifact therefore reproduces every result from the recorded replies, and Experiment 1 runs the query code with the dummy model.
The scripts for the empty-context control and the GPT-5 audit (`pipeline/empty_context/`, `pipeline/audit/`) are included as used, but they need API keys and are not run.
The conversion of the documents to Markdown (Section 5.1) is not included, because it needs the documents.

The device documents are not included because of copyright; `data/documents.csv` lists them.
For this reason, the document statistics in Table 4 cannot be reproduced.
The manual inspection of 60 pairs of audit responses (Section 7.4) is not part of the artifact.
Figures 1 and 2 are diagrams, and Table 6 lists the specifications of the LLMs.
The figure files may look slightly different with another Chrome version, but the values they show do not change.

## Notes on Reusability

The ground truth and the LLM answers can serve as a benchmark for new models.
Answers of a new model in the format of `data/llm_responses/llm_responses.csv` can be scored with `balanced_accuracy` in `src/iotqa/common.py`.
The function expects numeric labels: `LABEL_CODE` maps "Yes", "No", and "Unknown" to 1, 0, and 2, and `load_cases()` returns the ground truth in this form.
To query models again, obtain the documents listed in `data/documents.csv` and follow the header of `pipeline/query_llm.py`.
