param(
    [string]$Config = "",
    [string[]]$Genes = @(),
    [switch]$NoLora,
    [switch]$NoPdf,
    [switch]$RenderOnly,
    [switch]$RefreshCache,
    [switch]$OpenDashboard,
    [string]$Fasta1 = "",
    [string]$Fasta2 = "",
    [string]$Bundle = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }

$ArgsList = @((Join-Path $Root "run_pipeline.py"))
if ($Config) { $ArgsList += @("--config", $Config) }
if ($RefreshCache) { $ArgsList += "--refresh-cache" }
if ($NoLora) { $ArgsList += "--no-lora" }
if ($NoPdf) { $ArgsList += "--no-pdf" }
if ($RenderOnly) { $ArgsList += "--render-only" }
if ($Bundle) { $ArgsList += @("--bundle", $Bundle) }
if ($Fasta1) { $ArgsList += @("--fasta1", $Fasta1) }
if ($Fasta2) { $ArgsList += @("--fasta2", $Fasta2) }
if ($Genes -and $Genes.Count -gt 0) {
    $ArgsList += "--genes"
    $ArgsList += $Genes
}
if ($OpenDashboard) { $ArgsList += "--open-dashboard" }

& $Py @ArgsList
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
