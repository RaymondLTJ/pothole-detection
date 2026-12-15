$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$frontendDir = Join-Path $root "frontend"
$nodeModules = Join-Path $frontendDir "node_modules"

if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Host "npm was not found on PATH. Install Node.js 20.19+ (or 22.12+) and try again." -ForegroundColor Red
    exit 1
}

if (-not (Test-Path -LiteralPath $nodeModules)) {
    Write-Host "Frontend dependencies are missing." -ForegroundColor Red
    Write-Host "Run: npm --prefix frontend install" -ForegroundColor Yellow
    exit 1
}

Push-Location $frontendDir
try {
    Write-Host "Starting Vite dev server at http://127.0.0.1:5173" -ForegroundColor Green
    Write-Host "API requests are proxied to http://127.0.0.1:8000" -ForegroundColor DarkGray
    npm run dev
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
