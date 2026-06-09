#!/usr/bin/env bash
set -e

echo "=== Black (auto-format) ==="
uv run black backend/ main.py

echo ""
echo "=== Ruff (auto-fix) ==="
uv run ruff check --fix backend/ main.py

echo ""
echo "Formatting complete."
