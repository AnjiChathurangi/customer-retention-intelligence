$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot

$Python = Join-Path `
    $ProjectRoot `
    ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {

    throw "Project virtual environment not found."
}

Push-Location $ProjectRoot

try {

    & $Python -m uvicorn src.api.main:app `
        --host 127.0.0.1 `
        --port 8000

}
finally {

    Pop-Location
}