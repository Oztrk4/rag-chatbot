#!/usr/bin/env bash
set -e

echo "=== Black (format check) ==="
uv run black --check backend/ main.py

echo ""
echo "=== Ruff (lint) ==="
uv run ruff check backend/ main.py

echo ""
echo "All quality checks passed."
