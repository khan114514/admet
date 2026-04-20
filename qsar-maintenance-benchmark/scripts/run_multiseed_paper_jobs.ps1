[CmdletBinding()]
param(
    [string]$PythonEnv = "C:\Users\khan\miniconda3\envs\pytorch-new",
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

$runner = Join-Path $projectRoot "scripts\run_multiseed_endpoint_suite.py"
$aggregator = Join-Path $projectRoot "scripts\aggregate_multiseed_suite.py"
$controller = Join-Path $projectRoot "scripts\train_maintenance_controller.py"

Invoke-PythonStep -ScriptPath $runner -Arguments @(
    "--config-dir", (Join-Path $projectRoot "configs\generated"),
    "--generated-config-dir", (Join-Path $projectRoot "results\analysis\multiseed_base\generated_configs"),
    "--output-root", (Join-Path $projectRoot "results\runs_multiseed_base"),
    "--output-manifest", (Join-Path $projectRoot "results\manifests\chembl36_suite_multiseed_base_runs.json"),
    "--tag", "chembl36-suite-multiseed-base",
    "--seeds", $Seeds
)

Invoke-PythonStep -ScriptPath $aggregator -Arguments @(
    "--suite-manifest", (Join-Path $projectRoot "results\manifests\chembl36_suite_multiseed_base_runs.json"),
    "--output-dir", (Join-Path $projectRoot "results\analysis\chembl36_suite_multiseed_base")
)

Invoke-PythonStep -ScriptPath $controller -Arguments @(
    "--input", (Join-Path $projectRoot "results\analysis\chembl36_suite_multiseed_base\step_gap_vs_drift_mean.tsv"),
    "--output-dir", (Join-Path $projectRoot "results\analysis\maintenance_controller_multiseed_base")
)

Invoke-PythonStep -ScriptPath $runner -Arguments @(
    "--config-dir", (Join-Path $projectRoot "configs\tuned_backbone_highcap"),
    "--generated-config-dir", (Join-Path $projectRoot "results\analysis\multiseed_tuned_backbone_highcap\generated_configs"),
    "--output-root", (Join-Path $projectRoot "results\runs_multiseed_tuned_backbone_highcap"),
    "--output-manifest", (Join-Path $projectRoot "results\manifests\chembl36_suite_multiseed_tuned_backbone_highcap_runs.json"),
    "--tag", "chembl36-suite-multiseed-tuned-highcap",
    "--seeds", $Seeds
)

Invoke-PythonStep -ScriptPath $aggregator -Arguments @(
    "--suite-manifest", (Join-Path $projectRoot "results\manifests\chembl36_suite_multiseed_tuned_backbone_highcap_runs.json"),
    "--output-dir", (Join-Path $projectRoot "results\analysis\chembl36_suite_multiseed_tuned_backbone_highcap")
)

Invoke-PythonStep -ScriptPath $runner -Arguments @(
    "--config-dir", (Join-Path $projectRoot "configs\rf_backbone"),
    "--generated-config-dir", (Join-Path $projectRoot "results\analysis\multiseed_rf_backbone\generated_configs"),
    "--output-root", (Join-Path $projectRoot "results\runs_multiseed_rf_backbone"),
    "--output-manifest", (Join-Path $projectRoot "results\manifests\chembl36_suite_multiseed_rf_backbone_runs.json"),
    "--tag", "chembl36-suite-multiseed-rf",
    "--seeds", $Seeds
)

Invoke-PythonStep -ScriptPath $aggregator -Arguments @(
    "--suite-manifest", (Join-Path $projectRoot "results\manifests\chembl36_suite_multiseed_rf_backbone_runs.json"),
    "--output-dir", (Join-Path $projectRoot "results\analysis\chembl36_suite_multiseed_rf_backbone")
)

Write-Host "[done] Completed all multi-seed paper jobs."
