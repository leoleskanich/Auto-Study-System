#!/usr/bin/env bash
# Launch the StudyAI GUI on the Raspberry Pi (uses the .venv next to this file).
cd "$(dirname "$0")"
if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
fi
exec python3 study_gui.py "$@"
