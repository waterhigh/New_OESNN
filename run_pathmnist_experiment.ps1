param(
    [string]$PythonExe = "python",
    [string]$DataRoot = "./medmnist_data",
    [string]$ExperimentRoot = "./experiments/pathmnist_full",
    [string]$Device = "cuda",
    [int]$NumWorkers = 4,
    [switch]$SkipTrain,
    [switch]$SkipRobustness,
    [switch]$SkipEnergy,
    [switch]$ForceRetrain,
    [switch]$ForceReeval
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Runner = Join-Path $ScriptDir "run_pathmnist_experiment.py"

$ArgsList = @(
    $Runner,
    "--python-exe", $PythonExe,
    "--data-root", $DataRoot,
    "--experiment-root", $ExperimentRoot,
    "--device", $Device,
    "--num-workers", $NumWorkers
)

if ($SkipTrain) { $ArgsList += "--skip-train" }
if ($SkipRobustness) { $ArgsList += "--skip-robustness" }
if ($SkipEnergy) { $ArgsList += "--skip-energy" }
if ($ForceRetrain) { $ArgsList += "--force-retrain" }
if ($ForceReeval) { $ArgsList += "--force-reeval" }

& $PythonExe @ArgsList
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
