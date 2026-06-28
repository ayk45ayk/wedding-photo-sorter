# One-time setup. Run this on the RTX 3050 laptop, from inside the
# wedding-photo-sorter folder:   powershell -ExecutionPolicy Bypass -File .\setup.ps1
#
# Requires Python 3.12 installed (NOT 3.14 - ML wheels don't exist for it yet).
# Get it from https://www.python.org/downloads/release/python-3127/ and tick
# "Add python.exe to PATH" during install.

$ErrorActionPreference = "Stop"

Write-Host "Looking for Python 3.12..." -ForegroundColor Cyan
$py = $null
try { & py -3.12 --version *> $null; if ($?) { $py = "py -3.12" } } catch {}
if (-not $py) {
    Write-Host "Python 3.12 not found via 'py -3.12'." -ForegroundColor Red
    Write-Host "Install it from python.org (3.12.x), then re-run this script." -ForegroundColor Yellow
    exit 1
}

Write-Host "Creating virtual environment .venv ..." -ForegroundColor Cyan
iex "$py -m venv .venv"
$pip = ".\.venv\Scripts\python.exe -m pip"

iex "$pip install --upgrade pip"

Write-Host "Installing PyTorch (CUDA 12.1 build) ..." -ForegroundColor Cyan
iex "$pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"

Write-Host "Installing remaining requirements ..." -ForegroundColor Cyan
iex "$pip install -r requirements.txt"

Write-Host "`nVerifying GPU is visible to PyTorch ..." -ForegroundColor Cyan
iex ".\.venv\Scripts\python.exe -c `"import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')`""

Write-Host "`nDone. Activate the env with:  .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
