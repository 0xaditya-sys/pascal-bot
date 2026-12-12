@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PASCAL_TARGET=%CD%\Pascal-9B.gguf"
set "PASCAL_TEMP=%PASCAL_TARGET%.partial-%RANDOM%-%RANDOM%"
if exist "%PASCAL_TARGET%" (
    echo Pascal-9B.gguf already exists in this folder. Move it to download a new copy.
    pause
    exit /b 1
)
if exist "%PASCAL_TEMP%" exit /b 1
PART_COMMANDS
echo Verifying the complete model...
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; if ((Get-FileHash -LiteralPath $env:PASCAL_TEMP -Algorithm SHA256).Hash -ne 'MODEL_SHA256') {throw 'Checksum mismatch'}; [IO.File]::Move($env:PASCAL_TEMP,$env:PASCAL_TARGET)"
if errorlevel 1 goto failed
echo Ready: "%PASCAL_TARGET%"
pause
exit /b 0
:failed
if exist "%PASCAL_TEMP%" del /q "%PASCAL_TEMP%"
echo Download failed. Run this downloader again to retry.
pause
exit /b 1
