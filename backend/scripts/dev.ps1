# Windows-friendly equivalents of the Makefile targets.
# Usage: .\scripts\dev.ps1 db-up | db-down | db-reset | migrate | test | run | worker

param(
    [Parameter(Position = 0)]
    [ValidateSet("db-up", "db-down", "db-reset", "migrate", "migrate-test", "test", "run", "worker", "purge")]
    [string]$Target = "run"
)

$ErrorActionPreference = "Stop"
$Backend = Split-Path -Parent $PSScriptRoot
Set-Location $Backend

$Python = if (Test-Path "..\.venv\Scripts\python.exe") {
    (Resolve-Path "..\.venv\Scripts\python.exe").Path
} elseif (Test-Path ".venv\Scripts\python.exe") {
    (Resolve-Path ".venv\Scripts\python.exe").Path
} else {
    "python"
}

function Invoke-Docker {
    param([string[]]$Arguments)
    & docker @Arguments
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

switch ($Target) {
    "db-up"     { Invoke-Docker @("compose", "up", "-d", "db") }
    "db-down"   { Invoke-Docker @("compose", "down") }
    "db-reset"  { & $Python "scripts/manage.py" "db-reset" }
    "migrate"   { & $Python "-m" "alembic" "upgrade" "head" }
    "migrate-test" { & $Python "scripts/manage.py" "migrate-test" }
    "test"      { & $Python "scripts/run_tests.py" }
    "purge"     { & $Python "-m" "app.cli" "purge" "--yes" }
    "worker"    { & $Python "-m" "app.cli" "worker" }
    "run"       {
        & $Python "-m" "uvicorn" "app.api.main:create_app" "--factory" "--reload" "--host" "127.0.0.1" "--port" "8000"
    }
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
