$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$env:LOKY_MAX_CPU_COUNT = '4'
$env:MPLCONFIGDIR = Join-Path $root '.matplotlib-cache'
New-Item -ItemType Directory -Force -Path $env:MPLCONFIGDIR | Out-Null

$python = (& py -c "import sys; print(sys.executable)").Trim()

function Assert-LastExitCode {
    param([string]$Name)
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE"
    }
}

Push-Location 'apps/backend'
Write-Host '== Backend build =='
npm.cmd run build
Assert-LastExitCode 'Backend build'

Write-Host '== Backend tests =='
npm.cmd test -- --runInBand
Assert-LastExitCode 'Backend tests'
Pop-Location
Start-Sleep -Seconds 2

Write-Host '== Python unit tests =='
& $python -m unittest discover -s tests -v
Assert-LastExitCode 'Python unit tests'

Write-Host '== Build dataset =='
& $python scripts\build_dataset.py --config config\experiment.yaml
Assert-LastExitCode 'Build dataset'

Write-Host '== Extract features =='
& $python scripts\extract_features.py --features-config config\features.yaml --input-dir artifacts\datasets --output-dir artifacts\features
Assert-LastExitCode 'Extract features'

Write-Host '== Train models =='
& $python scripts\train_models.py --features-dir artifacts\features --output-dir artifacts\experiments
Assert-LastExitCode 'Train models'

Write-Host '== Generate figures =='
& $python scripts\generate_figures.py --experiments-dir artifacts\experiments --output-dir artifacts\figures
Assert-LastExitCode 'Generate figures'

Write-Host '== Build prospective dataset =='
& $python scripts\build_prospective_test.py
Assert-LastExitCode 'Build prospective dataset'

Write-Host '== Extract prospective features =='
& $python scripts\extract_features.py --features-config config\features.yaml --input-dir artifacts\prospective_test --output-dir artifacts\features_prospective --splits test
Assert-LastExitCode 'Extract prospective features'

Write-Host '== Controlled prospective experiment =='
& $python scripts\run_controlled_prospective_experiment.py
Assert-LastExitCode 'Controlled prospective experiment'

Write-Host '== Done =='
