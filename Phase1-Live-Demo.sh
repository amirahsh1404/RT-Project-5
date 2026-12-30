#!/usr/bin/env bash
# Run from the directory beside RT-Project-5. No downloads or output file changes.
set -eu
cd "$(dirname "$0")"
HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python - <<'PY'
from rt_attention.model import Pythia, validation_tokens
from rt_attention.quality import check
ids = validation_tokens()[:128]
rows = list(check(Pythia(2), ids))
print(len(ids), 'tokens')
for row in rows:
    print(row["test"], "W =", row["window"], "|", "PASS" if row["passed"] else "FAIL")
print(sum(r['passed'] for r in rows), '/', len(rows), 'passed')
if len(rows) != 13 or not all(row["passed"] for row in rows):
    raise SystemExit(1)
PY
