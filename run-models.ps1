# The corridor with real Liquid AI models, through Pithos on this computer's GPU:
#   powershell -ExecutionPolicy Bypass -File run-models.ps1
# flyvis-net needs flyvis.npz here (README, "With FlyVis"); -Models says where the .gguf files are.
# Results, in results\: d1-flyvis-net-10.csv (d1-2B as the planner's eyes) and lfm3-flyvis-net-10.csv (LFM3-1.7B as the planner itself).
param([string]$Models = "models", [int]$Seeds = 10, [string]$Reflex = "flyvis-net", [string]$Pithos = "")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) { py -3.12 -m venv .venv }
& $python -m pip install -q -r requirements.txt
if ($LASTEXITCODE) { throw "pip failed" }

if (-not $Pithos) {                                    # the published release, checked against its SHA-256
    $zip = "pithos-0.9.5-windows-x64.zip"
    if (-not (Test-Path .pithos)) {
        curl.exe -L -o $zip "https://github.com/benmaster82/Pithos/releases/download/v0.9.5/$zip"
        $hash = (Get-FileHash $zip -Algorithm SHA256).Hash
        if ($hash -ne "58B428B78191883A99A68A69FA8756E75C737EED73861758FF6C780F34A69BB4") { throw "$zip has an unexpected SHA-256: $hash" }
        Expand-Archive $zip .pithos
    }
    $Pithos = (Get-ChildItem .pithos -Recurse -Filter pithos.exe | Select-Object -First 1).FullName
}

function Measure-Model([string[]]$Serve, [int]$Port, [string[]]$Bench) {
    $server = Start-Process $Pithos -ArgumentList ($Serve + @("--server", "--port", "$Port")) -PassThru -WindowStyle Minimized
    try {
        $ready = $false
        foreach ($i in 1..120) {
            if ($server.HasExited) { throw "Pithos stopped while loading the model" }
            try { Invoke-WebRequest "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 2 | Out-Null; $ready = $true; break }
            catch { Start-Sleep 1 }
        }
        if (-not $ready) { throw "Pithos did not answer within two minutes" }
        & $python -m corridor bench --reflex $Reflex --seeds $Seeds --workers 1 --modes map @Bench
    } finally {
        if (-not $server.HasExited) { Stop-Process -Id $server.Id }
    }
}

Write-Host "`n== d1-2B sees, a script plans"
Measure-Model @("-m", "`"$Models\d1-2B-Q4_K_M.gguf`"", "--mmproj", "`"$Models\mmproj-d1-2B-F16.gguf`"") 8097 @("--d1", "--d1-url", "http://127.0.0.1:8097", "--latency", "--out", "results\d1-$Reflex-$Seeds.csv")
Write-Host "`n== LFM3-1.7B plans, told where the balls are"
Measure-Model @("-m", "`"$Models\LFM3-1.7B-Q4_K_M.gguf`"", "--reasoning", "off") 8098 @("--llm", "LFM3-1.7B", "--url", "http://127.0.0.1:8098/v1", "--out", "results\lfm3-$Reflex-$Seeds.csv")
