$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = "$PWD\src;$PWD\studio"
if (Test-Path "$PWD\.studio-env\Scripts\python.exe") {
    $python = "$PWD\.studio-env\Scripts\python.exe"
} elseif ($env:VIRTUAL_ENV) {
    $python = Join-Path $env:VIRTUAL_ENV "Scripts\python.exe"
} elseif (Test-Path "$PWD\.venv\Scripts\python.exe") {
    $python = "$PWD\.venv\Scripts\python.exe"
} else {
    $python = "python"
}
$env:MPLCONFIGDIR = "$PWD\tmp\studio\mpl"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$checkpoint = if ($env:MAMG_CHECKPOINT) { $env:MAMG_CHECKPOINT } else { "checkpoints/gated_s3_1bd64f00/inference.pt" }
if (!(Test-Path -LiteralPath $checkpoint -PathType Leaf)) {
    throw "Missing inference export. See studio/README.md for setup or open studio/web/index.html for the offline examples."
}
& $python studio/server.py
exit $LASTEXITCODE
