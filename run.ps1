param(
  [ValidateSet('setup','hardware','prepare','smoke','pilot','train','resume','evaluate','chat','api','web','package')]
  [string]$Action='chat',
  [string]$Data='data/processed/dbc679469cb5',
  [string]$Task='chat'
)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:PYTHONUTF8='1'
$env:NEXT_TELEMETRY_DISABLED='1'
$python = '.\.venv\Scripts\python.exe'
function Invoke-LocalPython {
    & $python @args
    if ($LASTEXITCODE) { throw "Python exited with $LASTEXITCODE" }
}
switch ($Action) {
  setup {
    if (!(Test-Path $python)) { python -m venv .venv }
    Invoke-LocalPython -m pip install -r requirements-v001.txt
    Invoke-LocalPython scripts/download_base.py
    Set-Location web
    npm.cmd ci
  }
  hardware { Invoke-LocalPython scripts/check_hardware.py }
  prepare {
    Invoke-LocalPython scripts/prepare_dataset.py
    Invoke-LocalPython scripts/verify_split.py $Data
  }
  smoke { Invoke-LocalPython scripts/train_sft.py $Data --include-unverified --smoke }
  pilot { Invoke-LocalPython scripts/train_sft.py $Data --include-unverified --steps 20 }
  train { Invoke-LocalPython scripts/train_sft.py $Data --include-unverified --output runs/full/baltiai-0.0.1 }
  resume { Invoke-LocalPython scripts/train_sft.py $Data --include-unverified --output runs/full/baltiai-0.0.1 --resume }
  evaluate { Invoke-LocalPython scripts/evaluate.py $Data }
  chat { Invoke-LocalPython scripts/chat.py --task $Task }
  api {
    New-Item -ItemType Directory -Force runs | Out-Null
    Invoke-LocalPython -m uvicorn api:app --app-dir scripts --host 127.0.0.1
  }
  web { Set-Location web; npm.cmd run dev }
  package { Invoke-LocalPython scripts/package_model.py }
}
