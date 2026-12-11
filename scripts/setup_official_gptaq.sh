#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-${ROOT}/third_party/GPTAQ}"
PIN="d6bd2e41e9abc8f22a76d6ea789c450b6c143ced"
URL="https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ.git"

if [[ -e "${DEST}/.git" ]]; then
  echo "GPTAQ checkout already exists: ${DEST}"
  echo "Remove it manually if you intentionally want a fresh clone."
  exit 1
fi
mkdir -p "$(dirname "${DEST}")"
git clone "${URL}" "${DEST}"
git -C "${DEST}" checkout --detach "${PIN}"

echo "Official GPTAQ checkout pinned at $(git -C "${DEST}" rev-parse HEAD)"
echo "Source: ${URL}"
echo "No upstream root license was declared when this integration was prepared; this script clones upstream rather than redistributing its source. Review upstream licensing before redistribution."
