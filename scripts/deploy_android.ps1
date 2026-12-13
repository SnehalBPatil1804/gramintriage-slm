param(
    [string]$GgufPath = "C:\Users\Snehal\.gemini\antigravity\scratch\rural-triage-slm\artifacts\gguf\gramin-triage-qwen2.5-1.5b-q4_k_m.gguf",
    [string]$DeviceSerial = ""
)

$Adb = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe"
$Apk = "C:\Users\Snehal\.gemini\antigravity\scratch\rural-triage-slm\android\app\build\outputs\apk\debug\app-debug.apk"

if (-not (Test-Path $Apk)) {
    Write-Error "APK not found at $Apk. Build with Gradle first."
    exit 1
}

$targetArgs = @()
if ($DeviceSerial -ne "") {
    $targetArgs = @("-s", $DeviceSerial)
}

Write-Host "Checking connected Android devices..."
& $Adb devices

Write-Host "Installing GraminTriage APK..."
& $Adb @targetArgs install -r $Apk

if (Test-Path $GgufPath) {
    $fileName = Split-Path $GgufPath -Leaf
    Write-Host "Pushing $fileName to /sdcard/Download/..."
    & $Adb @targetArgs push $GgufPath "/sdcard/Download/$fileName"
} else {
    Write-Warning "GGUF file not found at $GgufPath. APK installed; copy your .gguf to /sdcard/Download/ when ready."
}

Write-Host "Launching GraminTriage app..."
& $Adb @targetArgs shell am start -n com.gramintriage.app/.MainActivity
