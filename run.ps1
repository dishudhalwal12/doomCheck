# DoomFilter - one-click Docker start (Windows / PowerShell).
# Equivalent to running `docker compose up --build -d` from the repo root.
# If PowerShell blocks scripts, run:  powershell -ExecutionPolicy Bypass -File .\run.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw "Docker was not found. Install Docker Desktop (https://www.docker.com/products/docker-desktop/), start it, then re-run .\run.ps1"
}
docker compose version > $null 2>&1
if ($LASTEXITCODE -ne 0) {
    throw "Docker Compose v2 was not found. Update Docker Desktop, then re-run .\run.ps1"
}
docker info > $null 2>&1
if ($LASTEXITCODE -ne 0) {
    throw "Docker engine is not running. Start Docker Desktop, wait until the engine is running, then re-run .\run.ps1"
}

if (-not (Test-Path "backend\.env")) {
    Copy-Item "backend\.env.example" "backend\.env"
    Write-Host "Created backend\.env from backend\.env.example - add your LLM_API_KEY / LLM_BASE_URL / LLM_MODEL there to enable fact-checking. (Deepfake detection works without one.)"
}

Write-Host "Building the backend image (first run downloads several GB of dependencies + models and can take a while; later runs reuse the cache)..."
docker compose up --build -d
if ($LASTEXITCODE -ne 0) {
    throw "docker compose failed - see the output above. Logs: docker compose logs -f backend"
}

Write-Host "Waiting for http://127.0.0.1:8000/health ..."
$healthy = $false
for ($i = 0; $i -lt 60; $i++) {
    try {
        $null = Invoke-RestMethod "http://127.0.0.1:8000/health" -TimeoutSec 3
        $healthy = $true
        break
    } catch {
        Start-Sleep -Seconds 3
    }
}
if (-not $healthy) {
    throw "Backend did not become healthy. Check the logs: docker compose logs -f backend"
}

Write-Host ""
Write-Host "DoomFilter backend is up: http://127.0.0.1:8000  (interactive docs at /docs)"
Write-Host "Next: load the browser extension - chrome://extensions -> Developer mode -> Load unpacked -> select the extension folder in this repo."
Write-Host "Stop the backend with: docker compose down"
