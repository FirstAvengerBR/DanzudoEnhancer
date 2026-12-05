@echo off
setlocal
title DanzudoEnhancer - Compilar e Empacotar Release

cd /d "%~dp0"
echo ============================================================
echo   DANZUDO ENHANCER - COMPILACAO E PACOTE RELEASE (.ZIP)
echo ============================================================
echo.

if exist "dist\DanzudoEnhancer" (
    rmdir /s /q "dist\DanzudoEnhancer"
)
if exist "dist\DanzudoEnhancer-win-x64.zip" (
    del /f /q "dist\DanzudoEnhancer-win-x64.zip"
)

echo [1/4] Publicando Release win-x64 (sem simbolos .pdb)...
dotnet publish "src\DanzudoEnhancer.UI\DanzudoEnhancer.UI.csproj" -c Release -r win-x64 --self-contained false -p:DebugType=None -p:DebugSymbols=false -o "dist\DanzudoEnhancer"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERRO] Falha ao compilar o executavel Release.
    if /I not "%~1"=="--no-pause" pause
    exit /b 1
)

echo [2/4] Removendo arquivos .pdb residuais de pacotes nativos...
del /s /q "dist\DanzudoEnhancer\*.pdb" >nul 2>&1

echo [3/4] Incluindo LICENSE, THIRD_PARTY_NOTICES.md e setup Python no pacote...
copy /y "LICENSE" "dist\DanzudoEnhancer\LICENSE" >nul
copy /y "THIRD_PARTY_NOTICES.md" "dist\DanzudoEnhancer\THIRD_PARTY_NOTICES.md" >nul
copy /y "requirements.txt" "dist\DanzudoEnhancer\requirements.txt" >nul
copy /y "setup_python_venv.bat" "dist\DanzudoEnhancer\setup_python_venv.bat" >nul

echo [4/4] Gerando arquivo dist\DanzudoEnhancer-win-x64.zip para GitHub Releases...
powershell -NoProfile -Command "Compress-Archive -Path 'dist\DanzudoEnhancer\*' -DestinationPath 'dist\DanzudoEnhancer-win-x64.zip' -CompressionLevel Optimal -Force"
if %ERRORLEVEL% NEQ 0 (
    echo [ERRO] Falha ao compactar dist\DanzudoEnhancer-win-x64.zip.
    if /I not "%~1"=="--no-pause" pause
    exit /b 1
)

echo.
echo [OK] Executavel pronto em:
echo      %~dp0dist\DanzudoEnhancer\DanzudoEnhancer.exe
echo [OK] Pacote pronto para GitHub Releases em:
echo      %~dp0dist\DanzudoEnhancer-win-x64.zip
echo.
if /I not "%~1"=="--no-pause" pause
exit /b 0
