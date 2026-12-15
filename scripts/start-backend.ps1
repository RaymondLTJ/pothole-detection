[CmdletBinding()]
param(
    [switch]$Reload
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root "backend\.venv\Scripts\python.exe"
$backendDir = Join-Path $root "backend"

if (-not (Test-Path -LiteralPath $python)) {
    Write-Host "Backend virtual environment not found: $python" -ForegroundColor Red
    Write-Host "Create it with: py -3.11 -m venv backend\.venv" -ForegroundColor Yellow
    Write-Host "Then: backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt" -ForegroundColor Yellow
    exit 1
}

Push-Location $backendDir
try {
    $uvicornArgs = @(
        "-m", "uvicorn", "app.main:app",
        "--host", "127.0.0.1",
        "--port", "8000"
    )
    if ($Reload) {
        $uvicornArgs += "--reload"
    }

    Write-Host "Starting backend at http://127.0.0.1:8000" -ForegroundColor Green
    Write-Host "API docs: http://127.0.0.1:8000/docs" -ForegroundColor DarkGray
    & $python @uvicornArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
