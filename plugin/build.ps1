# Run from the project root in an x64 Visual Studio Developer PowerShell.
$ErrorActionPreference = "Stop"
if (!(Test-Path runs/vst-sdk/public.sdk/source/main/dllmain.cpp)) {throw "Place the VST3 SDK with submodules in runs/vst-sdk."}
if (!(Test-Path runs/vst-build/lib/Release/sdk.lib)) {
    cmake -S runs/vst-sdk -B runs/vst-build -A x64 -DSMTG_ENABLE_VSTGUI_SUPPORT=OFF -DSMTG_CREATE_PLUGIN_LINK=OFF -DSMTG_ENABLE_VST3_PLUGIN_EXAMPLES=OFF
    if ($LASTEXITCODE) {throw "SDK configure failed"}
    cmake --build runs/vst-build --target sdk --config Release
    if ($LASTEXITCODE) {throw "SDK build failed"}
}
$dest = 'runs/BardBridge.vst3/Contents/x86_64-win'
New-Item -ItemType Directory -Force $dest,runs/bridge-build | Out-Null
cl.exe /nologo /std:c++17 /utf-8 /EHsc /O2 /MD /LD /DRELEASE /DUNICODE /D_UNICODE /DSMTG_RENAME_ASSERT=1 /Iruns/vst-sdk /Foruns/bridge-build/ plugin/bridge.cpp runs/vst-sdk/public.sdk/source/main/dllmain.cpp runs/vst-sdk/public.sdk/source/vst/vstsinglecomponenteffect.cpp /link /LIBPATH:runs/vst-build/lib/Release sdk.lib sdk_common.lib base.lib pluginterfaces.lib user32.lib gdi32.lib shell32.lib ole32.lib comctl32.lib uuid.lib shlwapi.lib comdlg32.lib /IMPLIB:runs/bridge-build/BardBridge.lib /OUT:runs/BardBridge.vst3/Contents/x86_64-win/BardBridge.vst3
if ($LASTEXITCODE) {throw "VST3 build failed"}
Copy-Item runs/vst-sdk/LICENSE.txt runs/Steinberg-LICENSE.txt
Compress-Archive -Path runs/BardBridge.vst3,plugin/README.md,runs/Steinberg-LICENSE.txt -DestinationPath runs/BardBridge-local.zip -Force
