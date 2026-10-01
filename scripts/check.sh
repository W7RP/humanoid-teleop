#!/usr/bin/env bash
# Run every pre-commit check: formatting, lint, static types, tests.
#
# PYTHONPATH is cleared because a sourced ROS 2 environment prepends its
# Python 3.10 site-packages, which leak into this Python 3.12 venv (pytest
# then auto-loads ROS's launch_testing plugin and fails to import).
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH

uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest "$@"
