# WordQuest AI: unsigned local candidate build. No version edits or publication.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Repository,
    [Parameter(Mandatory=$true)][string]$OutputDirectory,
    [switch]$OwnerAuthorizedBuild
)
$ErrorActionPreference = 'Stop'
if (!$OwnerAuthorizedBuild) { throw 'Explicit owner authorization is required for this local unsigned test build.' }
$base = 'd1092b5d2ddc77002a14b6a84f3bb5ee84898ceb'
$candidate = '150a37dfb1472b00c3c5621fc6233c8d83d69857'
$baseRef = 'refs/heads/release-current'
$candidateRef = 'refs/heads/integration/v252-lena-voice-20261212'
$expectedPackage = 'com.kelimebulmacasi.a1.practice.fresh'
$repo = (Resolve-Path -LiteralPath $Repository).Path
$output = [IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $output) { throw 'OutputDirectory must not already exist.' }
$git = (Get-Command git -ErrorAction Stop).Source
function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed (exit $LASTEXITCODE): $Program" }
}
function Get-RemoteHead([string]$Ref) {
    $result = & $git -C $repo ls-remote --exit-code origin $Ref
    if ($LASTEXITCODE -ne 0 -or @($result).Count -ne 1) { throw "Cannot resolve remote ref $Ref" }
    return ($result -split '\s+')[0]
}
if ((Get-RemoteHead $baseRef) -ne $base) { throw 'Production head changed: coordinate before building.' }
if ((Get-RemoteHead $candidateRef) -ne $candidate) { throw 'Candidate head changed: review and repin before building.' }
$sdk = $env:ANDROID_HOME
if ([string]::IsNullOrWhiteSpace($sdk)) { $sdk = $env:ANDROID_SDK_ROOT }
if ([string]::IsNullOrWhiteSpace($sdk)) { throw 'ANDROID_HOME or ANDROID_SDK_ROOT is required.' }
$tools = Join-Path $sdk 'build-tools\35.0.0'
$aapt = Join-Path $tools 'aapt.exe'
$zipalign = Join-Path $tools 'zipalign.exe'
if (!(Test-Path -LiteralPath $aapt) -or !(Test-Path -LiteralPath $zipalign) -or !(Test-Path -LiteralPath (Join-Path $sdk 'platforms\android-35\android.jar'))) { throw 'Install Android platform 35 and build-tools 35.0.0 first.' }
$java = (Get-Command java -ErrorAction Stop).Source
$javaInfo = (& $java -version 2>&1 | Out-String)
if ($LASTEXITCODE -ne 0 -or $javaInfo -notmatch 'version "17(\.|")') { throw 'Use JDK 17 for this build.' }
$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) { $python = $py.Source; $pyArgs = @('-3') }
else { $python = (Get-Command python -ErrorAction Stop).Source; $pyArgs = @() }
$validator = Join-Path $PSScriptRoot 'verify_apk_pronunciation_assets_v1.py'
if (!(Test-Path -LiteralPath $validator)) { throw 'Place the companion pronunciation validator next to this script.' }
& $python @pyArgs -c 'import sys; sys.exit(0 if sys.version_info >= (3,11) else 1)'
if ($LASTEXITCODE -ne 0) { throw 'Python 3.11+ required.' }
New-Item -ItemType Directory -Path $output | Out-Null
$worktree = Join-Path $output 'candidate-source'
$log = Join-Path $output 'build.log'
Start-Transcript -Path $log | Out-Null
try {
    # No checkout/reset/clean of the owner's working directory, no force push.
    Invoke-Checked -Program $git -Arguments @('-C',$repo,'fetch','--no-tags','origin',$candidateRef)
    $actual = & $git -C $repo rev-parse FETCH_HEAD
    if ($LASTEXITCODE -ne 0 -or $actual -ne $candidate) { throw 'Candidate changed during fetch.' }
    Invoke-Checked -Program $git -Arguments @('-C',$repo,'worktree','add','--detach',$worktree,$candidate)
    $project = Join-Path $worktree 'android-current'
    $wrapper = Join-Path $project 'gradlew.bat'
    $gradleFile = Join-Path $project 'app\build.gradle.kts'
    $config = Get-Content -Raw -LiteralPath $gradleFile
    if ($config -notmatch 'versionCode\s*=\s*266\b' -or $config -notmatch 'versionName\s*=\s*"1\.0\.252"' -or $config -notmatch 'applicationIdSuffix\s*=\s*"\.fresh"' -or $config -notmatch 'noCompress\s*\+=\s*setOf\("ogg"\)') { throw 'Pinned build contract differs.' }
    Push-Location $project
    try {
        # Serial unit tests and unsigned assembly to limit memory pressure.
        Invoke-Checked -Program $wrapper -Arguments @('--no-daemon','--max-workers=1',':app:testOfflineUnitTest','--stacktrace')
        Invoke-Checked -Program $wrapper -Arguments @('--no-daemon','--max-workers=1',':app:assembleOffline','--stacktrace')
    } finally { Pop-Location }
    $apk = Join-Path $project 'app\build\outputs\apk\offline\app-offline-unsigned.apk'
    if (!(Test-Path -LiteralPath $apk)) { throw 'Expected unsigned offline APK not produced.' }
    $badging = & $aapt dump badging $apk
    if ($LASTEXITCODE -ne 0) { throw 'aapt validation failed.' }
    $packageLine = @($badging | Where-Object { $_ -like 'package: *' })
    if ($packageLine.Count -ne 1 -or $packageLine[0] -notmatch "name='$([regex]::Escape($expectedPackage))'" -or $packageLine[0] -notmatch "versionCode='266'" -or $packageLine[0] -notmatch "versionName='1\.0\.252'") { throw 'Package or baseline version mismatch.' }
    if ($badging -contains 'application-debuggable') { throw 'Candidate is debuggable.' }
    Invoke-Checked -Program $zipalign -Arguments @('-c','-v','4',$apk)
    & $python @pyArgs $validator --apk $apk --expected-count 9023 | Tee-Object -FilePath (Join-Path $output 'pronunciation-audit.json')
    if ($LASTEXITCODE -ne 0) { throw 'Pronunciation asset gate failed.' }
    if ((Get-RemoteHead $baseRef) -ne $base -or (Get-RemoteHead $candidateRef) -ne $candidate) { throw 'Remote changed during build; do not use output as current candidate.' }
    $destination = Join-Path $output 'WordQuestAI-candidate-unsigned.apk'
    Copy-Item -LiteralPath $apk -Destination $destination
    [ordered]@{
        candidate = $candidate; production_base = $base
        package = $expectedPackage; version_code = 266; version_name = '1.0.252'
        apk_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $destination).Hash.ToLowerInvariant()
        apk_bytes = (Get-Item -LiteralPath $destination).Length
        unit_tests_passed = $true; unsigned_candidate = $true
        device_upgrade_verified = $false; release_approved = $false
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $output 'candidate-build-evidence.json') -Encoding UTF8
    Write-Host "Unsigned test build ready: $destination"
    Write-Host 'Do not install over existing app or publish. Version and signing remain owner-controlled.'
} finally { Stop-Transcript | Out-Null }
