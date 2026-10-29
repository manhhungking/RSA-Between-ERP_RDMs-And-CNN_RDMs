# Read-only SHA-256 verification of every notebook image against original good/bad files.
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$summer = (Resolve-Path -LiteralPath (Join-Path $repo '..\..\..\..')).Path
$scenes = Join-Path $summer 'Stimulus\scenes'
$notebookImages = Join-Path $scenes 'placenet365-fine-tuned-RSA\scenes_all'
$parentImages = Join-Path $scenes 'scenes_all'
$missing = 0
$mismatch = 0
foreach ($kind in @('good', 'bad')) {
    $suffix = if ($kind -eq 'good') { 'a' } else { 'b' }
    for ($i = 1; $i -le 360; $i++) {
        $name = "$i$suffix.jpg"
        $source = Join-Path (Join-Path $scenes $kind) $name
        $targets = @((Join-Path $notebookImages $name), (Join-Path $parentImages $name))
        if (-not (Test-Path -LiteralPath $source)) { $missing++; continue }
        $sourceHash = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
        foreach ($target in $targets) {
            if (-not (Test-Path -LiteralPath $target)) { $missing++; continue }
            if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $sourceHash) {
                $mismatch++
                Write-Output "SHA-256 mismatch: $target"
            }
        }
    }
}
Write-Output "720 original images x 2 copies: missing=$missing, SHA-256 mismatches=$mismatch"
if ($missing -ne 0 -or $mismatch -ne 0) { exit 1 }
