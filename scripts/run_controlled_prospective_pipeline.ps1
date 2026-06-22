$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$env:LOKY_MAX_CPU_COUNT = '4'
$python = (& py -c "import sys; print(sys.executable)").Trim()

function Invoke-PipelineStep {
    param(
        [string]$Name,
        [scriptblock]$Command
    )
    Write-Host "== $Name =="
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE"
    }
}

Invoke-PipelineStep 'Build prospective dataset' {
    & $python scripts\build_prospective_test.py
}

Invoke-PipelineStep 'Extract prospective features' {
    & $python scripts\extract_features.py `
        --features-config config\features.yaml `
        --input-dir artifacts\prospective_test `
        --output-dir artifacts\features_prospective `
        --splits test
}

Invoke-PipelineStep 'Controlled prospective experiment' {
    & $python scripts\run_controlled_prospective_experiment.py
}

Write-Host '== Controlled prospective pipeline done =='
