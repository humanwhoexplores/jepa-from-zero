#!/usr/bin/env bash
# Run before every push. CPU only, fake data, ~30 seconds.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest -q
