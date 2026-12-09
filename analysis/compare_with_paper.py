"""Compare the reproduced results with the values printed in the paper.

Two kinds of checks:
1. Tables generated as LaTeX: every number and every significance mark (*, **, ***, n.s.) in the
   generated table rows must equal the one at the same position in the paper's table
   (expected/tables/, copied from the paper's LaTeX source). Labels and wording are not compared.
2. Selected values checked by paper_tables.py (tables and numbers in the text) and paper_text_values.py
   (numbers in the text): outputs/paper_tables/e0_checks.csv and outputs/paper_text/checks.csv. Each
   file must contain the full number of checks; a check passes within its stated tolerance.

Writes outputs/comparison_report.md and exits with status 1 if any check fails.

With arguments (paths of generated tables under outputs/, as in expected/tables/index.json), it
compares only those tables and prints the result; the walkthrough notebook uses this after each part.
"""
import json
import re
import sys

import pandas as pd

from iotqa import common as rc

NUM = r"(?<![\w.])[-+\u2212]?\d+(?:\.\d+)?"


def numbers(tex: str) -> list[str]:
    tex = re.sub(r"(?m)(?<!\\)%.*$", "", tex)
    tex = "\n".join(line for line in tex.splitlines() if "&" in line)
    tex = re.sub(r"\\(?:label|tablabel|ref|tabref|secref|figref|cite|Cref|cref)\{[^}]*\}", "", tex)
    tex = re.sub(r"\\(?:multirow|multicolumn|rotatebox|resizebox|setlength|cmidrule)[^\\\n]*", " ", tex)
    return [n.replace("\u2212", "-").lstrip("+") for n in re.findall(NUM, tex)]


def marks(tex: str) -> list[str]:
    """Significance marks (*, **, ***, n.s.) in the table rows, in order."""
    tex = re.sub(r"(?m)(?<!\\)%.*$", "", tex)
    tex = "\n".join(line for line in tex.splitlines() if "&" in line)
    return re.findall(r"(?<![\w*])(\*{1,3}|n\.s\.)(?![\w*])", tex)


ONLY = sys.argv[1:]
rows, failed = [], 0
for t in json.loads((rc.REPO_ROOT / "expected/tables/index.json").read_text()):
    if ONLY and t["generated"] not in ONLY:
        continue
    gen = rc.OUTPUT_DIR / t["generated"]
    if not gen.exists():
        rows.append((t["generated"], "MISSING", 0, "output not found; run the analysis scripts first"))
        failed += 1
        continue
    a = numbers(gen.read_text())
    b = numbers((rc.REPO_ROOT / t["expected"]).read_text())[t["skip_leading_numbers"]:]
    diffs = [(k, x, y) for k, (x, y) in enumerate(zip(a, b)) if x != y]
    ma, mb = marks(gen.read_text()), marks((rc.REPO_ROOT / t["expected"]).read_text())
    ok = len(a) == len(b) and not diffs and ma == mb
    failed += not ok
    note = "" if ok else (f"{len(a)} vs {len(b)} numbers; first differences (position, reproduced, paper): {diffs[:5]}"
                          + ("" if ma == mb else f"; significance marks differ ({len(ma)} vs {len(mb)})"))
    rows.append((t["generated"], "PASS" if ok else "FAIL", len(a), note))  # len(a): numbers compared

if ONLY:
    for g, r, n, note in rows:
        print(f"{r:7s} {g} ({n} numbers compared with the paper) {note}")
    sys.exit(1 if failed or len(rows) < len(ONLY) else 0)

# (file, number of checks it must contain)
check_files = {"paper_tables.py (additional checks of tables and values in the text)": (rc.OUTPUT_DIR / "paper_tables" / "e0_checks.csv", 115),
               "paper_text_values.py (values in the text)": (rc.OUTPUT_DIR / "paper_text" / "checks.csv", 80)}
value_rows = []
for name, (f, n_required) in check_files.items():
    c = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["status"])
    n_pass = int((c["status"] == "pass").sum())
    failed += (len(c) - n_pass) + (len(c) != n_required)
    value_rows.append((name, n_pass, len(c), n_required, c[c["status"] != "pass"]))

lines = ["# Comparison with the paper", "",
         "## Tables generated as LaTeX", "",
         "| Output | Result | Numbers compared (significance marks also compared) | Note |", "|---|---|---|---|"]
lines += [f"| `{g}` | {r} | {n} | {note} |" for g, r, n, note in rows]
lines += ["", "## Values checked by scripts", "", "A check passes when the reproduced value equals the paper's value within the stated tolerance.", ""]
for name, n_pass, n, n_required, bad in value_rows:
    lines += [f"- {name}: {n_pass} of {n} checks passed" + ("." if n == n_required else f" ({n_required} checks expected).")]
    for r in bad.itertuples():
        lines += [f"  - MISMATCH: {' | '.join(str(v) for v in r[1:])}"]
report = rc.OUTPUT_DIR / "comparison_report.md"
report.write_text("\n".join(lines) + "\n")

for g, r, n, note in rows:
    print(f"{r:7s} {g} ({n} numbers) {note}")
for name, n_pass, n, n_required, bad in value_rows:
    print(f"{'PASS' if n_pass == n == n_required else 'FAIL':7s} {name}: {n_pass} of {n} checks passed"
          + ("" if n == n_required else f" ({n_required} checks expected)"))
    for r in bad.itertuples():
        print(f"        MISMATCH: {' | '.join(str(v) for v in r[1:])}")
print(f"\n{'All checks passed.' if not failed else f'{failed} check(s) failed.'} Report: {report.relative_to(rc.REPO_ROOT)}")
sys.exit(1 if failed else 0)
