$ErrorActionPreference = 'Stop'
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
$n300 = [IO.Path]::GetFullPath((Join-Path $repo '..\..\..'))
$dataset = Join-Path $n300 'EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026'
$erpDir = Join-Path $dataset '06_ERP_real_world'
$outDir = Join-Path $repo 'RSA_Outputs\Canonical_Eye0p80_2026\provenance'
New-Item -ItemType Directory -Path $outDir -Force | Out-Null
function Get-RelativePath([string]$basePath,[string]$targetPath) {
    $base = [Uri](([IO.Path]::GetFullPath($basePath).TrimEnd('\') + '\'))
    $target = [Uri][IO.Path]::GetFullPath($targetPath)
    [Uri]::UnescapeDataString($base.MakeRelativeUri($target).ToString()).Replace('/','\')
}

$erpFiles = @(Get-ChildItem -LiteralPath $erpDir -File -Filter 'S*.erp' | Sort-Object Name)
if ($erpFiles.Count -ne 34) { throw "Expected 34 participant ERPsets, found $($erpFiles.Count)." }
$files = @($erpFiles)
$grand = Join-Path $dataset '07_grand_average\ERP_Grand_Averaged.erp'
if (-not (Test-Path -LiteralPath $grand)) { throw 'Grand-average ERP is missing.' }
$files += Get-Item -LiteralPath $grand
$files += Get-Item -LiteralPath (Join-Path $dataset 'binlist_individual_stimuli.txt')
$files += Get-Item -LiteralPath (Join-Path $repo 'EEG_Preprocessing\EEG_Preprocessing_Config.m')
$files += Get-Item -LiteralPath (Join-Path $repo 'EEG_Preprocessing\EEG_Preprocess_Step1_2_Core.m')
$files += Get-Item -LiteralPath (Join-Path $repo 'EEG_Preprocessing\EEG_Preprocess_Step3_Core.m')
$files += Get-Item -LiteralPath (Join-Path $repo 'EEG_Preprocessing\EEG_Preprocess_Step4_6_Core.m')

$manifest = foreach ($file in $files) {
    $hash = Get-FileHash -Algorithm SHA256 -LiteralPath $file.FullName
    [pscustomobject]@{
        relative_path = Get-RelativePath $n300 $file.FullName
        bytes = $file.Length
        sha256 = $hash.Hash.ToLowerInvariant()
        last_write_utc = $file.LastWriteTimeUtc.ToString('o')
    }
}
$manifest | Export-Csv -LiteralPath (Join-Path $outDir 'eeg_file_hashes_sha256.csv') -NoTypeInformation -Encoding UTF8

$archive = Join-Path $repo 'RSA_Outputs\Archive_Legacy_PreEye0p80_20261029'
$archiveManifest = foreach ($file in Get-ChildItem -LiteralPath $archive -Recurse -File) {
    $hash = Get-FileHash -Algorithm SHA256 -LiteralPath $file.FullName
    [pscustomobject]@{
        relative_path = Get-RelativePath $archive $file.FullName
        bytes = $file.Length
        sha256 = $hash.Hash.ToLowerInvariant()
    }
}
$archiveManifest | Export-Csv -LiteralPath (Join-Path $outDir 'legacy_archive_hashes_sha256.csv') -NoTypeInformation -Encoding UTF8

$cacheDir = Join-Path $repo 'RSA_Outputs\Canonical_Eye0p80_2026\cache'
$cacheManifest = foreach ($file in Get-ChildItem -LiteralPath $cacheDir -File -Filter '*.mat' | Sort-Object Name) {
    $hash = Get-FileHash -Algorithm SHA256 -LiteralPath $file.FullName
    [pscustomobject]@{
        relative_path = Get-RelativePath $repo $file.FullName
        bytes = $file.Length
        sha256 = $hash.Hash.ToLowerInvariant()
    }
}
$cacheManifest | Export-Csv -LiteralPath (Join-Path $outDir 'canonical_rsa_cache_hashes_sha256.csv') -NoTypeInformation -Encoding UTF8

$provenance = [ordered]@{
    status = 'FROZEN_BY_SHA256_MANIFEST'
    frozen_date = '2026-10-29'
    dataset_path = 'EEG_Reprocessed_PaperMethod_ICLabelEye0p80_2026 (sibling of the Searchlight workspace)'
    participants = 'S6-S39'
    n_participants = 34
    iclabel_eye_threshold = 0.80
    iclabel_muscle_threshold = 0.90
    event_bin_mapping = [ordered]@{
        good_attended = '1-360'
        good_distracted = '361-720'
        bad_attended = '721-1080'
        bad_distracted = '1081-1440'
    }
    accepted_trial_rule = 'ERP.ntrials.accepted > 0'
    rsa_normalization = 'electrode-wise zscore across all accepted stimulus bins per participant and time point before condition split'
    scalp_channels = 'ERP channels 4-29 (26 electrodes)'
    time_axis_ms = '-100:4:596'
    matlab = 'R2023a'
    iclabel_plugin = '1.6'
    firfilt_plugin = '2.8'
    erplab_processing = '12.01 for EventList/BinLister/ERP creation'
    legacy_archive = 'RSA_Outputs/Archive_Legacy_PreEye0p80_20261029 (local, checksum-verified, gitignored)'
    canonical_cache_path = 'RSA_Outputs/Canonical_Eye0p80_2026/cache (local, checksum-verified, gitignored)'
    alexnet_imagenet_cnn_rdm_provenance = [ordered]@{
        features_0 = 'stored feature RDM'
        features_3_6_8_10 = 'independently checkpoint-rebuilt feature RDMs from RSA_Outputs/Integrity_Audit/Full_Rebuild'
    }
    note = 'Canonical designation is based on the finalized preprocessing decision, not statistical significance.'
}
$provenance | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $outDir 'canonical_eeg_provenance.json') -Encoding UTF8
Write-Output "Frozen manifest: $($manifest.Count) canonical files; $($cacheManifest.Count) RSA caches; $($archiveManifest.Count) archived legacy files."
