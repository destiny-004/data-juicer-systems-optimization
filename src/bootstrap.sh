#!/usr/bin/env bash
set -euo pipefail
work="${DJ_STUDY_HOME:-$HOME/.cache/dj-course}"
mkdir -p "$work/tools"
py="${DJ_SYSTEM_PYTHON:-python3}"
if [[ ! -x "$work/tools/uv" ]]; then
    "$py" - "$work/tools/uv" <<'PY'
import io
import json
import platform
import sys
import urllib.request
import zipfile
from pathlib import Path

version = "0.9.18"
arch = platform.machine()
with urllib.request.urlopen(f"https://pypi.org/pypi/uv/{version}/json", timeout=45) as response:
    files = json.load(response)["urls"]
wheel = next(item for item in files if f"manylinux_2_17_{arch}" in item["filename"])
with urllib.request.urlopen(wheel["url"], timeout=120) as response:
    with zipfile.ZipFile(io.BytesIO(response.read())) as archive:
        member = next(name for name in archive.namelist() if name.endswith("/scripts/uv"))
        target = Path(sys.argv[1])
        target.write_bytes(archive.read(member))
        target.chmod(0o755)
PY
fi
export UV_CACHE_DIR="$work/uv-cache"
uv="$work/tools/uv"
if [[ ! -x "$work/venv/bin/python" ]]; then
    "$uv" venv --python "$py" "$work/venv"
fi
requirements="${DJ_REQUIREMENTS:-$(dirname "$0")/../requirements.lock}"
mapfile -t cpu_packages < <(awk '/^(torch|mpmath|networkx|sympy)==/ {print}' "$requirements")
if (( ${#cpu_packages[@]} )); then
    "$uv" pip install --python "$work/venv/bin/python" --no-deps "${cpu_packages[@]}" \
        --default-index https://download.pytorch.org/whl/cpu
fi
"$uv" pip install --python "$work/venv/bin/python" -r "$requirements" \
    --default-index https://pypi.org/simple
