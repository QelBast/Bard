$ErrorActionPreference = "Stop"
$python = Join-Path $HOME ".cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe"
if (Test-Path -LiteralPath $python) {
    & $python "$PSScriptRoot/build.py"
} else {
    uv run --script "$PSScriptRoot/build.py"
}
exit $LASTEXITCODE
