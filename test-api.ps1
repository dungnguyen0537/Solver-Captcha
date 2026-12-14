param(
    [string]$BaseUrl = "http://127.0.0.1:8080"
)

$Root = $PSScriptRoot
$Img1 = Join-Path $Root "examples\226md.png"
$Img2 = Join-Path $Root "examples\3b4we.png"

Write-Host "1) GET $BaseUrl/health"
(Invoke-RestMethod -Uri "$BaseUrl/health") | ConvertTo-Json

Write-Host "`n2) POST $BaseUrl/v1/ocr (curl multipart/form-data: 226md.png)"
curl.exe -s -X POST "$BaseUrl/v1/ocr" -F "file=@$Img1" -F "beam=5"
Write-Host ""

Write-Host "`n3) POST $BaseUrl/v1/ocr (raw binary image/png: 3b4we.png)"
curl.exe -s -X POST "$BaseUrl/v1/ocr?beam=5&whitelist=2345678bcdefgmnpwxy" `
  -H "Content-Type: image/png" `
  --data-binary "@$Img2"
Write-Host ""

Write-Host "`n4) POST $BaseUrl/v1/ocr/batch (JSON Base64: 226md.png + 3b4we.png)"
$b1 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($Img1))
$b2 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($Img2))
$body = @{ images = @($b1, $b2); beam = 5 } | ConvertTo-Json
(Invoke-RestMethod -Method Post -Uri "$BaseUrl/v1/ocr/batch" -ContentType "application/json" -Body $body) | ConvertTo-Json -Depth 5
