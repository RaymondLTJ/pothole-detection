[CmdletBinding()]
param(
    [switch]$Production
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$backendScript = Join-Path $PSScriptRoot "start-backend.ps1"
$frontendScript = Join-Path $PSScriptRoot "start-frontend.ps1"

if ($Production) {
    $distIndex = Join-Path $root "frontend\dist\index.html"
    if (-not (Test-Path -LiteralPath $distIndex)) {
        Write-Host "Production frontend build not found." -ForegroundColor Red
        Write-Host "Run: npm --prefix frontend run build" -ForegroundColor Yellow
        exit 1
    }

    Write-Host "Serving the built frontend from FastAPI." -ForegroundColor Green
    Write-Host "Open: http://127.0.0.1:8000" -ForegroundColor Green
    & $backendScript
    exit $LASTEXITCODE
}

if (-not (Test-Path -LiteralPath (Join-Path $root "frontend\node_modules"))) {
    Write-Host "Frontend dependencies are missing." -ForegroundColor Red
    Write-Host "Run: npm --prefix frontend install" -ForegroundColor Yellow
    exit 1
}

if (-not (Test-Path -LiteralPath (Join-Path $root "backend\.venv\Scripts\python.exe"))) {
    Write-Host "Backend virtual environment is missing." -ForegroundColor Red
    Write-Host "Run: py -3.11 -m venv backend\.venv" -ForegroundColor Yellow
    exit 1
}

Write-Host "Starting backend and frontend in separate windows." -ForegroundColor Green
Start-Process -FilePath "powershell.exe" -ArgumentList @(
    "-NoExit",
    "-ExecutionPolicy", "Bypass",
    "-File", "`"$backendScript`""
)

Start-Sleep -Seconds 2
Write-Host "Frontend: http://127.0.0.1:5173" -ForegroundColor Green
Write-Host "Backend:  http://127.0.0.1:8000" -ForegroundColor Green
& $frontendScript
exit $LASTEXITCODE
