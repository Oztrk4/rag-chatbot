$ErrorActionPreference = "Stop"

Write-Host "=== Black (format check) ===" -ForegroundColor Cyan
uv run black --check backend/ main.py
if (-not $?) { exit 1 }

Write-Host ""
Write-Host "=== Ruff (lint) ===" -ForegroundColor Cyan
uv run ruff check backend/ main.py
if (-not $?) { exit 1 }

Write-Host ""
Write-Host "All quality checks passed." -ForegroundColor Green
