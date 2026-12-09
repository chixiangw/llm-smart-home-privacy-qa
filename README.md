# Not Yet Ready for Prime Time: LLMs Struggle to Answer IoT Privacy Questions

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chixiangw/llm-smart-home-privacy-qa/blob/main/walkthrough.ipynb)

This repository is the artifact of the paper "Not Yet Ready for Prime Time: LLMs Struggle to Answer IoT Privacy Questions" (Proceedings on Privacy Enhancing Technologies, 2027, issue 2).
It contains the ground-truth dataset, the responses of 10 LLMs to 115 privacy and security questions about 14 smart-home devices, the code that queried the LLMs, and the code that reproduces the paper's tables and figures.
[ARTIFACT-APPENDIX.md](ARTIFACT-APPENDIX.md) describes the evaluation for the PoPETs artifact badges.

## Quick start

You can reproduce the results with either of two files:

- `reproduce.sh` runs all analyses, writes the tables and figures to `outputs/`, and compares the results with the paper.
- `walkthrough.ipynb` (Jupyter notebook) runs the same steps and then shows each main result of the paper next to the reproduced values.

There are three ways to set up and run these files.
Option 1 runs the walkthrough notebook on Google Colab and needs no installation on your computer.
Options 2 and 3 install the environment on your computer, for example if you prefer to work locally or if Google Colab is not available.
All three options run the same code and give the same results.

### Option 1: Google Colab (no installation)

[Open the walkthrough notebook in Google Colab](https://colab.research.google.com/github/chixiangw/llm-smart-home-privacy-qa/blob/main/walkthrough.ipynb) and choose **Runtime > Run all**.
You need to log in a Google account.
The first cell downloads this repository and installs the environment on the Colab machine.
The full notebook takes about 20 minutes on the standard Colab runtime.

### Option 2: Local installation without Docker

`setup.sh` installs uv, Python 3.12.6, and the packages in `uv.lock` into `.venv/`, and tests the environment.
`reproduce.sh` then runs all analyses (see Run time and expected output below).

```bash
./setup.sh
./reproduce.sh
```

To use the walkthrough notebook instead of `reproduce.sh`, run `.venv/bin/jupyter lab walkthrough.ipynb`.

### Option 3: Docker

This option runs the code in an isolated environment (a Docker container) and requires Docker on your computer.
The commands build the image, test the environment, and run all analyses.

```bash
docker build -t iotqa .
docker run --rm iotqa ./test.sh
docker run --rm -v "$PWD/outputs:/artifact/outputs" iotqa ./reproduce.sh
```

To use the walkthrough notebook instead of `reproduce.sh`, run the following command and open the address that it prints:

```bash
docker run --rm -p 8888:8888 -v "$PWD/outputs:/artifact/outputs" iotqa jupyter lab --ip=0.0.0.0 --allow-root --no-browser walkthrough.ipynb
```

### Run time and expected output

On a laptop, `reproduce.sh` takes 5 to 10 minutes, and the walkthrough notebook about 6 minutes.
On Google Colab, the walkthrough notebook takes about 20 minutes, including the setup.
A successful run ends with the message `All checks passed.`, and `outputs/comparison_report.md` lists every check.
The figures are not compared automatically.

## Walkthrough notebook

The notebook on Google Colab and the local notebook are the same file. The Colab link opens `walkthrough.ipynb` directly from this repository.
The first cell detects where the notebook runs. On Colab, it downloads the repository and installs the environment; in Docker or after `./setup.sh`, it uses the installed environment.

## Repository layout

| Path | Content |
|---|---|
| `data/` | Released data (see below) |
| `analysis/` | One script for each group of results in the paper |
| `src/iotqa/` | Shared code: data loading, metrics, and statistical tests |
| `pipeline/` | The query scripts used for the paper, run here with a dummy model, and the demo and replay test |
| `expected/tables/` | The paper's tables, used for the comparison |
| `walkthrough.ipynb` | The walkthrough notebook |
| `reproduce.sh`, `test.sh`, `setup.sh`, `Dockerfile` | Running the analyses and setting up the environment |

## Data

| File in `data/` | Content |
|---|---|
| `questions.csv`, `questions.txt` | The 115 Essential Questions (EQs) and their 21 categories |
| `devices.csv` | The 14 devices and the IDs of their documents |
| `documents.csv` | List of the 28 user manuals and privacy policies (the documents are not included) |
| `models.csv` | The 10 LLMs |
| `prompts/` | The prompt templates |
| `annotations/annotations.csv` | Annotators' responses for each device, EQ, and document |
| `annotations/ground_truth.csv` | Ground truth for the Policy, Manual, and Combined conditions |
| `expert_check/expert_check.csv` | The independent expert's labels for 100 sampled cases |
| `llm_responses/llm_responses.csv` | LLM answers: 10 models, 4 conditions, 1,610 cases |
| `empty_context/empty_context_responses.csv` | Empty-context control: 6 models, 2 conditions, 3 replies per case |
| `audit/` | Audit of GPT-5 and GPT-5 mini (Prompts 1 to 3) |

In `annotations.csv`, A1 and A2 annotated the user manual and A3 and A4 the privacy policy.
AE is the final annotation of each document, decided by the adjudicating expert annotator when the two annotators disagreed.
Field1 is the answer, Field2 is whether the document contains the information, and Field3 is whether the answer is inferred (1 = Yes, 0 = No).
<!-- For three cases (Arlo EQ89 Manual, Aqara EQ78 Policy, and Yale EQ41 Policy), the ground truth is "Yes" although the final annotation has Field2 = 0. -->
Each condition has 1,610 cases (14 devices × 115 EQs), and ground-truth labels and LLM answers are "Yes", "No", or "Unknown".
Each prompt was sent to each LLM three times, and the final answer is the majority vote of the recognized replies ("Yes", "No", or "Unknown").
<!-- If none of the three replies was recognized, the final answer is "Unknown". This happened in 524 cases with a document (483 of them for Llama 3.1 8B and 41 for Claude 3 Haiku) and in no case without a document. -->
<!-- The two query scripts break ties differently.
With a document, one "Yes", one "No", and one "Unknown" give "Unknown"; without a document, they give "Yes".
For the No Context condition, only the counts of the replies were stored, not the reply texts. -->

<!-- The audit files give the number of quotes in each response and the number found in the document instead of the quote text. -->
<!-- In the free text, passages copied from the converted documents are replaced with "[document text removed]". -->

## AI use

We prepared this artifact with the assistance of Claude Opus 5.5 and GPT Astra 6.2 (December 2026).
These models helped to convert our original Jupyter notebooks and Python code into organized and clean scripts and files, to remove unnecessary comments from the original code, to add comments that explain each script, to write supporting files such as `setup.sh`, and to check that the artifact reproduces the values in the paper.
The authors reviewed all outputs and are responsible for the accuracy and integrity of the artifact.

## License

The code is licensed under the PolyForm Noncommercial License 1.0.0 ([LICENSE](LICENSE)), and the data under CC BY-NC 4.0 ([LICENSE-DATA](LICENSE-DATA)).

## Citation

To be updated.

```bibtex
@article{iotqa2027,
  title   = {Not Yet Ready for Prime Time: LLMs Struggle to Answer IoT Privacy Questions},
  journal = {Proceedings on Privacy Enhancing Technologies},
  year    = {2027},
  number  = {2}
}
```
