param(
    [string]$HostAddr = "0.0.0.0",
    [int]$Port = 8080,
    [int]$Workers = 8,
    [int]$Beam = 5,
    [string]$Model = ""
)

$Root = $PSScriptRoot
$Exe = Join-Path $Root "target\release\captcha-i2t.exe"
if (-not (Test-Path $Exe)) {
    Write-Host "[build] Dang bien dich ban release..."
    Push-Location $Root
    cargo build --release
    Pop-Location
}

if ([string]::IsNullOrWhiteSpace($Model)) {
    $Univ = Join-Path $Root "models\universal_int8.ci2t"
    if (Test-Path $Univ) {
        $Model = $Univ
    } else {
        $Model = Join-Path $Root "models\captcha_v2_int8.ci2t"
    }
}

& $Exe serve --model $Model --host $HostAddr --port $Port --workers $Workers --beam $Beam
