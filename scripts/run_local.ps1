# DentalAI Local Launcher (Windows PowerShell)
# Starts the local FastAPI backend (port 8000) and Vite React frontend (port 5173).
param(
    [string]$ModelPath = "",
    [string]$AdapterPath = "",
    [switch]$SeedDemoClinic
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if ($SeedDemoClinic) {
    Write-Host "Seeding fictional local demo clinic SQLite DB..."
    python scripts/seed_demo_clinic.py
}

if ($ModelPath) { $env:DENTALAI_MODEL_PATH = $ModelPath }
if ($AdapterPath) { $env:DENTALAI_ADAPTER_PATH = $AdapterPath }

Write-Host "Starting DentalAI FastAPI backend on http://127.0.0.1:8000 ..."
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$RepoRoot'; python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"

Write-Host "Starting DentalAI React frontend on http://localhost:5173 ..."
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$RepoRoot\frontend'; npm run dev"
Write-Host "DentalAI launched locally (zero external AI APIs)."
