#!/usr/bin/env bash
# Run the query pipeline checks, then every analysis script in order, then compare the results
# with the paper.
# Usage: ./reproduce.sh   (uses .venv/ from setup.sh if present, otherwise `python`, as in Docker)
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${PYTHON:-}" ]; then
  if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=python; fi
fi
export PYTHON
mkdir -p outputs/logs

# Query pipeline (the paper's query scripts with the dummy model; no API keys, no network).
printf "%-28s" "pipeline_demo"
pipeline/demo/run_demo.sh > outputs/logs/pipeline_demo.log 2>&1 && echo "done" \
  || { echo "FAILED; see outputs/logs/pipeline_demo.log"; exit 1; }
printf "%-28s" "pipeline_replay_test"
$PYTHON pipeline/test_query_replay.py > outputs/logs/pipeline_replay_test.log 2>&1 && echo "done" \
  || { echo "FAILED; see outputs/logs/pipeline_replay_test.log"; exit 1; }

SCRIPTS=(
  paper_tables                # Tables 1-3, quadrants, category tests, kappa, and other checked values
  dataset_eq_categories       # Appendix C figure
  dataset_gt_per_device       # Appendix B.1 figure
  dataset_gt_per_category     # Appendix B.1 figure
  annotator_agreement         # Section 4.6.4
  expert_check                # Section 4.6.5
  context_conditions_figure   # Figure 3 and its appendix table
  context_conditions_tests    # Table 2 and the per-LLM appendix table
  per_device                  # Appendix B.2 figure
  common_reference            # Section 6.2 and Appendix B.6
  info_availability_figure    # Figure 4
  empty_context               # Appendix B.3 table
  empty_context_all_llms      # Section 6.3 text
  category_heatmap            # Figure 5
  document_selection          # Section 6.5
  document_selection_table    # Section 6.5 table
  error_types                 # Section 7.1
  error_types_lowest_eqs      # Section 7.1
  error_types_tables          # Appendix B.5 and B.7 tables
  annotator_disagreement      # Appendix B.8
  gpt5_error_heatmap          # Figure 6
  audit_analysis              # Section 7.3 and Appendix B.9
  appendix_tables             # Tables 5, 16, and 17
  paper_text_values           # values in the text of Sections 4 to 7
)

for s in "${SCRIPTS[@]}"; do
  start=$(date +%s)
  printf "%-28s" "$s"
  if $PYTHON "analysis/$s.py" > "outputs/logs/$s.log" 2>&1; then
    echo "done ($(( $(date +%s) - start )) s)"
  else
    echo "FAILED; see outputs/logs/$s.log"
    exit 1
  fi
done
echo
$PYTHON analysis/compare_with_paper.py
