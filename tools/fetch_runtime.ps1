# Fills runtime/ with the DLLs the installer ships next to the app:
# ONNX Runtime with WebGPU and the DirectX shader compiler, from Microsoft's onnxruntime-webgpu
# package, and the Visual C++ runtime, from the local Visual Studio installation.
#
#     powershell -ExecutionPolicy Bypass -File tools/fetch_runtime.ps1
$ErrorActionPreference = "Stop"

$wheel = "https://files.pythonhosted.org/packages/dd/f3/6294f9617e97035771593d604729a420a848150054cc1c422a47a4915412/onnxruntime_webgpu-1.27.0-cp313-cp313-win_amd64.whl"
$sha256 = "c45377099fcf23ae87427eb52e2b1d35415cabb4e3419dc645f9ee08f730e9aa"

$runtime = Join-Path $PSScriptRoot "..\runtime"
New-Item -ItemType Directory -Force $runtime | Out-Null
$temp = Join-Path ([IO.Path]::GetTempPath()) "open-sampler-runtime"
New-Item -ItemType Directory -Force $temp | Out-Null

$zip = Join-Path $temp "onnxruntime.zip"
Invoke-WebRequest $wheel -OutFile $zip -UseBasicParsing
if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $sha256) { throw "onnxruntime-webgpu checksum does not match" }

Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::OpenRead($zip)
try {
    $wanted = @{
        "onnxruntime/capi/onnxruntime.dll" = "onnxruntime.dll"
        "onnxruntime/capi/dxcompiler.dll"  = "dxcompiler.dll"
        "onnxruntime/capi/dxil.dll"        = "dxil.dll"
        "onnxruntime/LICENSE"              = "LICENSE-onnxruntime.txt"
        "onnxruntime/ThirdPartyNotices.txt" = "ThirdPartyNotices-onnxruntime.txt"
    }
    foreach ($entry in $archive.Entries) {
        if ($wanted.ContainsKey($entry.FullName)) {
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $runtime $wanted[$entry.FullName]), $true)
        }
    }
} finally {
    $archive.Dispose()
}

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -property installationPath
$crt = Get-ChildItem "$vs\VC\Redist\MSVC\*\x64\Microsoft.VC14*.CRT" -Directory | Sort-Object FullName | Select-Object -Last 1
if (-not $crt) { throw "Visual C++ redistributable not found in $vs" }
foreach ($dll in "msvcp140.dll", "msvcp140_1.dll", "msvcp140_atomic_wait.dll", "vcruntime140.dll", "vcruntime140_1.dll") {
    Copy-Item (Join-Path $crt.FullName $dll) $runtime -Force
}
Get-ChildItem $runtime | Format-Table Name, Length
