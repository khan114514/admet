[CmdletBinding()]
param(
    [string]$PythonEnv = "C:\Users\khan\miniconda3\envs\pytorch-new",
    [string]$Fractions = "0.1,0.3,0.5",
    [string]$Seeds = "11,17,23"
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonArgs = @("run", "-p", $PythonEnv, "--no-capture-output", "python")

function Invoke-PythonStep {
    param(
        [Parameter(Mandatory = $true)]
        [string]$ScriptPath,

        [Parameter(Mandatory = $true)]
        [string[]]$Arguments
    )

    Write-Host "[step] $ScriptPath $($Arguments -join ' ')"
    & conda @pythonArgs $ScriptPath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed with exit code ${LASTEXITCODE}: $ScriptPath"
    }
}

Set-Location -LiteralPath $projectRoot

$runner = ".\scripts\run_replay_fraction_sensitivity.py"
$aggregator = ".\scripts\aggregate_replay_fraction_sensitivity.py"

Invoke-PythonStep -ScriptPath $runner -Arguments @(
    "--config-dir", ".\configs\generated",
    "--generated-config-dir", ".\results\analysis\replay_fraction_sensitivity\generated_configs",
    "--output-root", ".\results\runs_replay_fraction_sensitivity",
    "--output-manifest", ".\results\manifests\replay_fraction_sensitivity_runs.json",
    "--fractions", $Fractions,
    "--seeds", $Seeds,
    "--tag", "replay-fraction-sensitivity"
)

Invoke-PythonStep -ScriptPath $aggregator -Arguments @(
    "--suite-manifest", ".\results\manifests\replay_fraction_sensitivity_runs.json",
    "--output-dir", ".\results\analysis\replay_fraction_sensitivity"
)

Write-Host "[done] Replay-fraction sensitivity jobs completed."
