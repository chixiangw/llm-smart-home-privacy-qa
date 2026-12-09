#!/usr/bin/env bash
# [ARTIFACT-DUMMY] Demo A: run the paper's query scripts on a made-up device with five Essential
# Questions. The command lines are the same as in the paper's runs; the dummy model answers with the
# replies in demo_replies.json instead of an online LLM. Takes a few seconds.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -z "${PYTHON:-}" ]; then
  if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=python; fi
fi
OUT=outputs/pipeline_demo/
rm -rf "$OUT" && mkdir -p "$OUT"
export IOTQA_DUMMY_REPLIES=pipeline/demo/demo_replies.json

echo "== With a context document (query_llm.py)"
# Arguments: model, device, prompt template, questions, document, output folder, chunking, answer mode,
# temperature, number of queries per prompt.
$PYTHON pipeline/query_llm.py dummy demo_smart_plug data/prompts/with_context_prompt_3wayans.txt \
  pipeline/demo/demo_questions.txt pipeline/demo/demo_smart_plug.md "$OUT" wholedoc 3way 0 3 > "${OUT}query_with_context.log" 2>&1 \
  || { cat "${OUT}query_with_context.log"; exit 1; }

echo "== Without context (query_llm_no_context.py)"
printf 'Demo Smart Plug DP-1\n' > "$OUT/demo_device_list.txt"
# Arguments: model, prompt template, device list, questions, output folder, chunking, document, temperature,
# number of queries per prompt.
$PYTHON pipeline/query_llm_no_context.py dummy data/prompts/no_context_prompt_3wayans.txt "$OUT/demo_device_list.txt" \
  pipeline/demo/demo_questions.txt "$OUT" no_context no_context 0 3 > "${OUT}query_no_context.log" 2>&1 \
  || { cat "${OUT}query_no_context.log"; exit 1; }

$PYTHON pipeline/demo/show_demo_result.py "$OUT"
