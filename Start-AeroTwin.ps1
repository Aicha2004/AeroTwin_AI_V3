$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python -c "import torch, numpy, fastapi, uvicorn, multipart"
if ($LASTEXITCODE -ne 0) { throw "Required packages missing. Run: python -m pip install -r requirements.txt" }
python -m uvicorn main:app --host 127.0.0.1 --port 8002
