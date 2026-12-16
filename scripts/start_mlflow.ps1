# Start the Customer Retention Intelligence
# Platform MLflow tracking server.

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot

$Python = Join-Path `
    $ProjectRoot `
    ".venv\Scripts\python.exe"

$StorageDir = Join-Path `
    $ProjectRoot `
    "mlflow_storage"

$DatabasePath = Join-Path `
    $StorageDir `
    "tracking.db"

$ArtifactDir = Join-Path `
    $StorageDir `
    "artifacts"

if (-not (Test-Path $Python)) {

    throw "Project virtual environment not found."
}

if (-not (Test-Path $DatabasePath)) {

    throw "Existing MLflow tracking database not found."
}

New-Item `
    -ItemType Directory `
    -Force `
    -Path $ArtifactDir | Out-Null

$DatabaseUri = "sqlite:///" + (
    $DatabasePath.Replace('\', '/')
)

Write-Host "Starting MLflow tracking server"

Write-Host "Project: $ProjectRoot"

Write-Host "Database: $DatabasePath"

Write-Host "Artifacts: $ArtifactDir"

Write-Host "Tracking URI: http://127.0.0.1:5000"

Push-Location $ProjectRoot

try {

    & $Python -m mlflow server `
        --backend-store-uri $DatabaseUri `
        --serve-artifacts `
        --artifacts-destination $ArtifactDir `
        --host 127.0.0.1 `
        --port 5000

    if ($LASTEXITCODE -ne 0) {

        throw "MLflow server exited with an error."
    }

}
finally {

    Pop-Location
}