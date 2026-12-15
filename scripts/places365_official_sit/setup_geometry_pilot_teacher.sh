#!/bin/bash
# OFFLINE ONLY: validate locally uploaded teacher files; never download/install.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-/path/to/mcr2diff_project}"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
python scripts/places365_official_sit/check_geometry_pilot_offline.py
