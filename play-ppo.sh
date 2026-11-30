#!/usr/bin/env bash
# Launch the local human/PPO browser demo from Git Bash.
set -eu
cd "$(dirname "$0")"
python_bin="${PPO_PYTHON:-../../repo/csce642-deepRL/.venv/Scripts/python.exe}"
if [[ ! -f "$python_bin" ]]; then python_bin=python; fi
exec "$python_bin" play_ppo.py "$@"
