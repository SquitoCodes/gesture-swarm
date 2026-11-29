#!/usr/bin/env bash
# One-time setup: virtual env, dependencies, then the test suite.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else "Python 3.12+ needed. On macOS: brew install python@3.12, then PYTHON=python3.12 ./setup.sh")'

"$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# gym-pybullet-drones isn't on PyPI. Install it pinned and without its heavy
# extras (torch, stable-baselines3), which this project doesn't need yet.
pip install --no-deps "gym-pybullet-drones @ git+https://github.com/learnsyslab/gym-pybullet-drones.git@781e4340fd1a83d643ae8f874b9ec0172d0a99d3"

python -m pytest -q
echo
echo "Ready. Try:  source .venv/bin/activate && python -m gesture_swarm.app --input keyboard"
