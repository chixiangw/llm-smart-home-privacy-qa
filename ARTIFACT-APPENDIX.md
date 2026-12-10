# Artifact Appendix

Paper title: **Not Yet Ready for Prime Time: LLMs Struggle to Answer IoT Privacy Questions**

Requested Badge(s):
  - [x] **Available**
  - [x] **Functional**
  - [x] **Reproduced**

## Description

This artifact accompanies the paper "Not Yet Ready for Prime Time: LLMs Struggle to Answer IoT Privacy Questions" (Proceedings on Privacy Enhancing Technologies, 2027, issue 2).
The paper evaluates how well 10 large language models (LLMs) answer 115 privacy and security questions (Essential Questions, EQs) about 14 smart-home devices.
Each LLM receives the device's privacy policy, its user manual, both documents, or no document.

The artifact contains:

- the human-labeled ground-truth dataset;
- all LLM answers used in the paper;
- the code that queried the LLMs;
- the analysis code that reproduces the paper's tables and data figures and compares the tables and selected values with the paper;
- a walkthrough notebook (`walkthrough.ipynb`) that runs all steps and shows each main result next to the values in the paper.

The README describes the released files.

### Security/Privacy Issues and Ethical Concerns

The experiments make no calls to LLM APIs and need no credentials.
The data contain no personal information.
Annotators are identified only by their role, and the LLM answers concern public product documents.
The Institutional Review Board of the authors' institution reviewed the annotation study and determined it to be exempt.
We paid the student annotators US$18 per hour and the independent expert US$22 per hour.

The user manuals and privacy policies are third-party copyrighted documents, so the artifact does not include them.
In the released free text (LLM replies, annotator notes, and audit explanations), the marker "[document text removed]" identifies removed passages. Some annotation notes retain excerpts from public support pages.
The audit files give the number of quotes instead of the quote text.

## Basic Requirements

### Hardware Requirements

No GPU is needed.
On a local computer, 4 GB of free memory is sufficient.
On Google Colab, the standard CPU runtime is sufficient.
We tested the artifact on an Apple M2 Pro laptop with 16 GB of memory and on GitHub Actions Linux machines (amd64).

### Software Requirements

The requirements depend on how the artifact is run (see Set Up the Environment):

| Option | Requirements |
|---|---|
| 1. Google Colab | A web browser and a Google account |
| 2. Local installation without Docker | A Unix shell with `bash` and `curl` (tested on macOS and Linux) |
| 3. Docker | Docker (tested with Docker Engine 29.5 on macOS and Ubuntu 24.04) |

All three options use Python 3.12.6 and the exact package versions in `uv.lock`, installed with uv (uv 0.11.21 is installed if uv is missing).
The main packages are numpy 2.3.5, pandas 2.3.3, scipy 1.16.3, statsmodels 0.14.5, scikit-learn 1.7.2, plotly 6.4.0, kaleido 1.2.0, and JupyterLab (for the notebook).

Kaleido needs Chrome or Chromium to write the PDF and PNG figures.
The Docker image contains Chromium.
`setup.sh` downloads Chrome for Testing only if no Chrome or Chromium is installed, and on Colab the first cell of the notebook downloads it together with the system libraries that it needs.
Without Chrome, all analyses and checks still run, and each figure is written only as an HTML file.

All data are in the repository, and no model or API key is needed.

### Estimated Time and Storage Consumption

| Step | Time | Storage |
|---|---|---|
| Repository | | 25 MB |
| Environment: `setup.sh` (Option 2) or Docker image build (Option 3) | 2 to 5 min | 0.4 GB in `.venv/` (0.7 GB if Chrome is downloaded), or 2.9 GB for the image |
| Experiment 1 (query pipeline) | under 1 min | 1 MB |
| Experiment 2 (all results) | 5 to 10 min | 50 MB |

We measured these times on the laptop described above.
On the standard Colab runtime, the whole notebook, including the setup, took about 20 minutes in our test.
The times on Colab depend on the machine that Colab assigns.

## Environment

### Accessibility

The artifact is available at https://github.com/chixiangw/llm-smart-home-privacy-qa (branch `main`).
The code is licensed under the PolyForm Noncommercial License 1.0.0 (`LICENSE`), and the data under CC BY-NC 4.0 (`LICENSE-DATA`).

### Set Up the Environment

The artifact can be run in three ways, in the same order as in the README.
All three run the same code and give the same results.

#### Option 1: Google Colab (no local installation)

Open the notebook on Google Colab with the following link and choose **Runtime > Run all**:
https://colab.research.google.com/github/chixiangw/llm-smart-home-privacy-qa/blob/main/walkthrough.ipynb

The link opens the file `walkthrough.ipynb` of this repository.
The first cell of the notebook downloads the repository and sets up the environment on the Colab machine.

#### Option 2: Local installation without Docker

```bash
git clone https://github.com/chixiangw/llm-smart-home-privacy-qa.git
cd llm-smart-home-privacy-qa
./setup.sh
```

`setup.sh` installs uv if it is missing, creates the environment in `.venv/`, and runs `test.sh`.
To use the notebook, run `.venv/bin/jupyter lab walkthrough.ipynb`.

#### Option 3: Docker

```bash
git clone https://github.com/chixiangw/llm-smart-home-privacy-qa.git
cd llm-smart-home-privacy-qa
docker build -t iotqa .
```

To use the notebook, run the following command and open the address that it prints:

```bash
docker run --rm -p 8888:8888 -v "$PWD/outputs:/artifact/outputs" iotqa jupyter lab --ip=0.0.0.0 --allow-root --no-browser walkthrough.ipynb
```

### Testing the Environment

| Option | How to run the test |
|---|---|
| 1. Google Colab | Part 2 of the notebook |
| 2. Without Docker | `./test.sh` |
| 3. Docker | `docker run --rm iotqa ./test.sh` |

The test prints the package versions, loads the data, computes one value of the paper, and writes one figure.
It ends with:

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

The study has two stages, querying the 10 LLMs (Section 5) and analyzing their answers (Sections 6 and 7).
The artifact does not repeat the online LLM queries, because they need paid API access, LLM replies are not deterministic, and several of the 10 models are no longer available (see Limitations).
Therefore, the two experiments cover the two stages as follows:

- Experiment 1 (query stage) runs the paper's query scripts with a dummy model instead of the online LLMs. The code that queried the online LLMs is included in these scripts but commented out.
- Experiment 2 (analysis stage) recomputes the paper's tables, figures, and values from the recorded LLM answers in `data/`.

The notebook runs both experiments (Parts 3 and 4) and then shows each main result next to the values in the paper (Parts 5 to 10).
The commands below run the same steps without the notebook.

#### Experiment 1: Query pipeline (with a dummy model)

- Time: 1 human-minute + 1 compute-minute.
- Supports: the query method (Section 5) and the LLM answers that Main Results 2 to 6 use.

`pipeline/query_llm.py` (with-context conditions) and `pipeline/query_llm_no_context.py` (No Context) are the scripts that collected the LLM answers.
In these copies, the lines that call the online LLMs are commented out (marked `[ARTIFACT-OFF]`), and lines that call a dummy model are added (marked `[ARTIFACT-DUMMY]`; see `pipeline/dummy_model.py`).
The header of `pipeline/query_llm.py` explains how to restore the online queries.
The dummy model makes no network call.
It returns either replies written in advance (demo) or the replies that the real models gave (replay).
The query scripts of the empty-context control (`pipeline/empty_context/`) and the GPT-5 audit (`pipeline/audit/`) are included for reference. They require API keys and separate collection inputs. The artifact does not run them.

```bash
# Without Docker
pipeline/demo/run_demo.sh
.venv/bin/python pipeline/test_query_replay.py

# With Docker
docker run --rm iotqa pipeline/demo/run_demo.sh
docker run --rm iotqa python pipeline/test_query_replay.py
```

- The demo runs both scripts on a fictional device document (`pipeline/demo/demo_smart_plug.md`) with five EQs. It prints the first prompt, the three replies, and the final answer for each question, and ends with `Demo A: all final answers as expected.`
- The replay test passes the recorded replies of all 48,300 with-context cases through the query and aggregation functions of `query_llm.py`. It ends with `Replay test: 48300 cases; 0 differ from the released answers []`, which shows that the released answers follow from the recorded replies. For No Context, only the counts of the replies were recorded, so these cases cannot be replayed.

#### Experiment 2: All results (analysis of the recorded answers)

- Time: 1 human-minute + 5 to 10 compute-minutes.
- Supports: Main Results 1 to 6.

```bash
# Without Docker
./reproduce.sh

# With Docker
docker run --rm -v "$PWD/outputs:/artifact/outputs" iotqa ./reproduce.sh
```

`reproduce.sh` runs Experiment 1, then each analysis script in `analysis/`, and finally `analysis/compare_with_paper.py`.
The comparison checks each generated table against the paper's table (`expected/tables/`), including the significance marks, and checks selected values from other tables and from the text.
The run ends with `All checks passed.`, and `outputs/comparison_report.md` lists every check.

The figures are written to `outputs/` in three formats and are not compared automatically.
The PDF files are the figures of the paper, the notebook shows the PNG files, and the HTML files are interactive versions that load the Plotly library from the internet.

The following table maps each analysis script to the results in the paper.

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
| `paper_text_values.py` | Values in the text of Sections 4 to 7 |

## Limitations

**Online LLM queries.**
The artifact does not repeat the online LLM queries, because they need paid API access and credits, a full run is costly, and LLM replies are not deterministic.
In addition, several of the 10 LLMs can no longer be queried in the form that we used, and more will become unavailable over time.
The deprecation pages of the providers (read on December 9, 2026) give the following status:

- Claude 3 Haiku (`claude-3-haiku-20240307`) was retired on April 20, 2026.
- Gemini 2.0 Flash (`gemini-2.0-flash`) was shut down on June 1, 2026.
- Gemini 2.5 Flash (`gemini-2.5-flash`) was shut down on December 1, 2026, and requests are now routed to a newer model.
- Llama 4 Maverick (`meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8`) was removed from the serverless API of Together AI on March 31, 2026.
- The model `deepseek-chat` (DeepSeek V3) was moved to newer model versions after our original experiment, and DeepSeek announced that the name would be discontinued on July 24, 2026.
- GPT-5 and GPT-5 mini are deprecated and will be shut down on December 11, 2026, and GPT-4o mini (`gpt-4o-mini-2024-07-18`) on January 14, 2027.
- Llama 3.1 8B and Llama 3.2 11B were queried through the Dartmouth AI API, which needs a Dartmouth API key.

A new query run would therefore use other model versions, and its results would differ from the paper.
The artifact reproduces every result from the recorded replies in `data/`, and Experiment 1 runs the query code with a dummy model.

**Parts of the paper that the artifact does not reproduce.**

- The device documents are not included because of copyright; `data/documents.csv` lists them. Therefore, the document statistics in Table 4 cannot be reproduced, and the conversion of the documents to Markdown (Section 5.1) is not included.
- The manual inspection of 60 pairs of audit responses (Section 7.4) is not part of the artifact.
- Figures 1 and 2 (diagrams) and Table 6 (specifications of the LLMs) contain no computed results.

**Figures.**
The figure files may look slightly different with another Chrome version, but the values that they show do not change.

## Notes on Reusability

The ground truth and the LLM answers can be used as a benchmark for new models.
Answers of a new model in the format of `data/llm_responses/llm_responses.csv` can be scored with `balanced_accuracy` in `src/iotqa/common.py`.
This function expects numeric labels.
`LABEL_CODE` maps "Yes", "No", and "Unknown" to 1, 0, and 2, and `load_cases()` returns the ground truth in this form.
To query new models, obtain the documents listed in `data/documents.csv` and follow the header of `pipeline/query_llm.py`.
