$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot

$Python = Join-Path `
    $ProjectRoot `
    ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw "Project virtual environment not found."
}

Set-Location $ProjectRoot

& $Python -m streamlit run dashboard/app.py `
    --server.address 127.0.0.1 `
    --server.port 8501