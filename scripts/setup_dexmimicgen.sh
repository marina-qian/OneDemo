#!/usr/bin/env bash
# Run inside a fresh Python 3.10 environment.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEPENDENCY_ROOT="${DEPENDENCY_ROOT:-${ROOT}/third_party/dexmimicgen}"
"${PYTHON_BIN}" - "${ROOT}" "${DEPENDENCY_ROOT}" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
dependencies = Path(sys.argv[2]).expanduser().resolve()
if sys.version_info[:2] != (3, 10):
    raise SystemExit("DexMimicGen requires the tested Python 3.10 environment")
provenance = json.loads((root / "requirements/dexmimicgen-sources.json").read_text())
repositories = []
for name, spec in provenance["repositories"].items():
    checkout = dependencies / name
    if not checkout.exists():
        checkout.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", spec["url"], str(checkout)], check=True)
        subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", spec["revision"]], check=True)
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if revision != spec["revision"]:
        raise SystemExit(f"{checkout}: expected revision {spec['revision']}, got {revision}")
    if spec["patch"]:
        patch = root / "patches/dexmimicgen" / spec["patch"]
        command = ["git", "-C", str(checkout), "apply"]
        applied = subprocess.run(command + ["--reverse", "--check", str(patch)], capture_output=True)
        if applied.returncode:
            subprocess.run(command + ["--check", str(patch)], check=True)
            subprocess.run(command + [str(patch)], check=True)
    repositories.append(checkout)
subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(root / "requirements/dexmimicgen.txt"),
                "--extra-index-url", "https://download.pytorch.org/whl/cu128"], check=True)
command = [sys.executable, "-m", "pip", "install", "-c", str(root / "requirements/dexmimicgen.txt")]
for checkout in repositories:
    command.extend(["-e", str(checkout)])
command.extend(["-e", str(root)])
subprocess.run(command, check=True)
PY
