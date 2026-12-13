# Fetches llama.cpp for on-device Android NDK compilation
$TargetDir = Join-Path $PSScriptRoot "app\src\main\cpp\third_party\llama.cpp"
if (Test-Path $TargetDir) {
    Write-Host "llama.cpp already present at $TargetDir"
    exit 0
}
New-Item -ItemType Directory -Force -Path (Split-Path $TargetDir) | Out-Null
git clone --depth 1 -c core.longpaths=true --filter=blob:none --sparse https://github.com/ggml-org/llama.cpp.git $TargetDir
if ($LASTEXITCODE -eq 0) {
    Push-Location $TargetDir
    git -c core.longpaths=true sparse-checkout set --no-cone "/*" "!/ui"
    Pop-Location
    Write-Host "Successfully cloned llama.cpp. Rebuild with Gradle to enable native GGUF inference."
} else {
    Write-Error "Failed to clone llama.cpp. Check internet connectivity."
}
