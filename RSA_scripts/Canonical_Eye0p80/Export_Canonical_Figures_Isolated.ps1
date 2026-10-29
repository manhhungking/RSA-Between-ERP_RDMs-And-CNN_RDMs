$ErrorActionPreference = 'Stop'
$matlab = (Get-Command matlab -ErrorAction Stop).Source
$scriptDir = $PSScriptRoot.Replace('\','/')
for ($item = 1; $item -le 9; $item++) {
    Write-Output "Exporting canonical RSA figure $item/9 in an isolated MATLAB process."
    & $matlab -batch "addpath('$scriptDir'); Generate_Canonical_RSA_Figures($item)"
    if ($LASTEXITCODE -ne 0) { throw "MATLAB figure export $item failed." }
}
& $matlab -batch "run('$scriptDir/Generate_Canonical_Tstat_Figures.m')"
if ($LASTEXITCODE -ne 0) { throw 'MATLAB t-statistic figure export failed.' }
