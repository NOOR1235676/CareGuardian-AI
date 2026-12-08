# CareGuardian AI - build the standalone executables (Section 15)
#
# Run from the project root with the virtual environment active:
#     .\deployment\build_exe.ps1
#
# Output (folder dist\):
#   CareGuardianCore.exe    serial bridge, gesture classifier, fusion engine,
#                           SQLite logger, LED control, audio acknowledgement
#   CareGuardianClient.exe  API client
#   config.json, models\, data\   (the .exe reads these from its own folder)
#
# Whisper (voice) and MediaPipe (pose) are left out of the .exe because of
# their size; they run from the Python environment (python careguardian_core.py --voice --pose).

$ErrorActionPreference = "Stop"
pip install pyinstaller

$exclude = @("faster_whisper", "ctranslate2", "mediapipe", "cv2", "torch",
             "sounddevice", "streamlit", "fastapi", "uvicorn", "plotly",
             "matplotlib", "IPython", "pytest")
$excludeArgs = $exclude | ForEach-Object { "--exclude-module", $_ }

pyinstaller --noconfirm --clean --onefile --name CareGuardianCore `
    --hidden-import pyttsx3.drivers `
    --hidden-import pyttsx3.drivers.sapi5 `
    --hidden-import sklearn.ensemble._forest `
    --hidden-import sklearn.tree._classes `
    @excludeArgs `
    careguardian_core.py

pyinstaller --noconfirm --clean --onefile --name CareGuardianClient `
    @excludeArgs `
    api\client.py

New-Item -ItemType Directory -Force dist\models, dist\data | Out-Null
Copy-Item config.json dist\ -Force
if (Test-Path models\gesture_rf.joblib) {
    Copy-Item models\gesture_rf.joblib dist\models\ -Force
} else {
    Write-Warning "models\gesture_rf.joblib not found - train the gesture model first"
}

Get-ChildItem dist\*.exe | ForEach-Object {
    "{0}  {1:N1} MB" -f $_.Name, ($_.Length / 1MB)
}
Write-Host "Done. Test on a machine without Python: dist\CareGuardianCore.exe --simulate"
