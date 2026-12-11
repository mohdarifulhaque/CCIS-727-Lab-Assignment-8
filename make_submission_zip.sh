#!/usr/bin/env bash
# Builds the Canvas ZIP from an executed run. No model weights, venv or cloned repo are included.
set -euo pipefail
cd "$(dirname "$0")"
NB=Lab8_VJEPA21_Similarity.ipynb
ZIP=Lab8_Ariful_Haque_VJEPA21.zip

[ -f outputs/results.json ] || { echo "outputs/results.json missing: run the notebook first"; exit 1; }
python3 - "$NB" <<'EOF'
import json, sys
nb = json.load(open(sys.argv[1]))
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
if not all(c.get("outputs") for c in code):
    sys.exit("notebook has code cells without saved outputs: run it first")
if any(o.get("output_type") == "error" for c in code for o in c["outputs"]):
    sys.exit("notebook contains an error output: fix and re-run")
if "unknown (not a git checkout)" in json.dumps(nb):
    sys.exit("notebook was not run against the official repo clone: run setup_env.sh and re-run")
print("notebook check OK")
EOF
rm -f "$ZIP"
zip -r -q "$ZIP" "$NB" README.md vjepa21_similarity.py requirements.txt setup_env.sh make_submission_zip.sh \
    inputs outputs -x '*.DS_Store' -x '*__pycache__*'
echo "wrote $ZIP ($(du -h "$ZIP" | cut -f1))"
unzip -l "$ZIP"
