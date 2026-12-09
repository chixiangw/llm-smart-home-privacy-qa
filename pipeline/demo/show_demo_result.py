"""[ARTIFACT-DUMMY] Show the result files of Demo A and check the final answers.

Prints the first prompt that the query script built (with the made-up document in it), then the
three replies and the final answer for each question. Exits with status 1 if a final answer is not
the one that the scripts' rules give for the replies in demo_replies.json.
"""
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
# Expected final answers for the replies in demo_replies.json (with context, then without context).
# Without context, a reply that is not Yes, No, or Unknown is not counted, and a tie goes to Yes.
EXPECTED = {"with context": ["Yes", "No", "Unknown", "Unknown", "Unknown"],
            "no context": ["Yes", "No", "Yes", "Unknown", "Unknown"]}
ok = True
for name, path in (("with context", out / "dummy" / "demo_smart_plug_json.txt"),
                   ("no context", out / "dummy" / "no_context" / "dummy_no_context_json.txt")):
    d = json.loads(path.read_text(encoding="utf-8"))
    qs = next(iter(d["devices"].values()))
    first = next(iter(qs.values()))
    prompt = (first["result"]["result_per_chunk"]["wholedoc"]["prompt"] if name == "with context"
              else first["prompt_content"])
    print(f"\n--- {name}: output file {path}\n--- first prompt sent to the model:\n{prompt}\n")
    print(f"{'question':10s} {'replies (Yes/No/Unknown/Others counted)':42s} final answer")
    for k, (q, v) in enumerate(qs.items()):
        st = v["result"]["statistics"]
        counts = f"Yes {st['Yes']}, No {st['No']}, Unknown {st['Unknown']}, Others {st.get('Others', 0)}"
        print(f"{q:10s} {counts:42s} {st['aggregated_result']}")
        ok &= st["aggregated_result"] == EXPECTED[name][k]
print("\nDemo A: all final answers as expected." if ok else "\nDemo A: unexpected final answer.")
sys.exit(0 if ok else 1)
