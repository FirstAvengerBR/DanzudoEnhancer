@echo off
setlocal
title DanzudoEnhancer

cd /d "%~dp0"
set "EXE_PATH=%~dp0dist\DanzudoEnhancer\DanzudoEnhancer.exe"

if not exist "%EXE_PATH%" (
    echo [INFO] Executavel Release ainda nao compilado. Gerando pela primeira vez...
    call "%~dp0compilar_release.bat" --no-pause
    if errorlevel 1 (
        echo [ERRO] Falha ao gerar o executavel Release.
        pause
        exit /b 1
    )
)

start "" "%EXE_PATH%"
exit /b 0
