$ErrorActionPreference = "Stop"

Write-Host "=== Black (auto-format) ===" -ForegroundColor Cyan
uv run black backend/ main.py

Write-Host ""
Write-Host "=== Ruff (auto-fix) ===" -ForegroundColor Cyan
uv run ruff check --fix backend/ main.py

Write-Host ""
Write-Host "Formatting complete." -ForegroundColor Green
