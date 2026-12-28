# Windows PowerShell 5.1 or PowerShell 7. No credentials are stored by this script.
[CmdletBinding()]
param([string]$Archive, [switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path $PSScriptRoot -Parent) 'veilx_data'
$pack = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'runtime-manifest.json') | ConvertFrom-Json
$files = @($pack.files.PSObject.Properties)
function Test-RuntimeFile([string]$Path, [string]$Hash) {
    return (Test-Path -LiteralPath $Path -PathType Leaf) -and
        ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -eq $Hash)
}

$missing = @()
foreach ($file in $files) {
    $dest = Join-Path $root $file.Name
    if (Test-Path -LiteralPath $dest) {
        if (-not (Test-RuntimeFile $dest $file.Value)) {
            throw "Unexpected file at $dest. Back it up and move it aside before retrying."
        }
    } else {
        $missing += $file
    }
}
if (!$missing.Count) {
    Write-Host "Verified all $($files.Count) runtime files in $root"
    exit 0
}
if ($CheckOnly) { throw "Missing $($missing.Count) runtime files under $root." }

$temp = Join-Path ([IO.Path]::GetTempPath()) ('runtime-' + [guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($temp)
try {
    if (!$Archive) {
        if (!(Get-Command gh.exe -ErrorAction SilentlyContinue)) {
            throw 'Install GitHub CLI, then run gh auth login with the account that owns the private archive.'
        }
        Write-Host "Downloading $($pack.archive) from the private release..."
        & gh.exe release download inference-v1 --repo github.com/MeezaUni/Project-Runtimes --pattern $pack.archive --dir $temp
        if ($LASTEXITCODE -ne 0) { throw 'Check gh auth status and private repository access.' }
        $Archive = Join-Path $temp $pack.archive
    }
    if (!(Test-RuntimeFile $Archive $pack.sha256)) { throw 'Archive SHA-256 mismatch or file missing.' }

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead((Get-Item -LiteralPath $Archive).FullName)
    try {
        if ($zip.Entries.Count -ne $files.Count) { throw 'Unexpected archive contents.' }
        foreach ($file in $files) {
            $entry = $zip.GetEntry($file.Name)
            if (!$entry) { throw "Missing entry $($file.Name)" }
            $stage = Join-Path $temp $file.Name
            [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($stage))
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $stage)
            if (!(Test-RuntimeFile $stage $file.Value)) { throw "Bad checksum for $($file.Name)" }
        }
    } finally { $zip.Dispose() }

    # Only add missing files. An interrupted copy can be resumed by running again.
    foreach ($file in $missing) {
        $dest = Join-Path $root $file.Name
        [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($dest))
        [IO.File]::Move((Join-Path $temp $file.Name), $dest)
        if (!(Test-RuntimeFile $dest $file.Value)) { throw "Copy verification failed for $dest" }
    }
    Write-Host "Verified all $($files.Count) runtime files in $root"
} finally {
    if ([IO.Path]::GetDirectoryName($temp).TrimEnd('\') -eq [IO.Path]::GetTempPath().TrimEnd('\') -and
        [IO.Path]::GetFileName($temp) -match '^runtime-[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $temp -Recurse -Force
    }
}
