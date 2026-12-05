@echo off
setlocal
title DanzudoEnhancer - Configurar Ambiente Python CUDA (.venv)

cd /d "%~dp0"
set "CUDA_TAG=%~1"
if "%CUDA_TAG%"=="" set "CUDA_TAG=cu130"

echo ============================================================
echo   DANZUDO ENHANCER - SETUP DO WORKER PYTHON CUDA (.venv)
echo ============================================================
echo.
echo Perfil CUDA selecionado: %CUDA_TAG%
echo   - Padrao (cu130): NVIDIA RTX serie 50 (Blackwell)
echo   - Opcional: execute "setup_python_venv.bat cu126" para RTX 20/30/40
echo.

where py >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    py -3.12 --version >nul 2>&1
    if %ERRORLEVEL% EQU 0 (
        set "PY_CMD=py -3.12"
    ) else (
        set "PY_CMD=py -3"
    )
) else (
    set "PY_CMD=python"
)

echo [1/4] Criando ambiente virtual isolado em .venv (%PY_CMD%)...
%PY_CMD% -m venv .venv
if %ERRORLEVEL% NEQ 0 (
    echo [ERRO] Nao foi possivel criar .venv. Verifique se o Python 3.11/3.12 esta instalado.
    pause
    exit /b 1
)

echo [2/4] Atualizando pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip

echo [3/4] Instalando PyTorch CUDA (%CUDA_TAG%)...
".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/%CUDA_TAG%
if %ERRORLEVEL% NEQ 0 (
    echo [ERRO] Falha ao instalar PyTorch %CUDA_TAG%. Tente: setup_python_venv.bat cu126
    pause
    exit /b 1
)

echo [4/4] Instalando Spandrel e dependencias do worker...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if %ERRORLEVEL% NEQ 0 (
    echo [ERRO] Falha ao instalar requirements.txt.
    pause
    exit /b 1
)

echo.
echo Verificando CUDA + Spandrel:
".venv\Scripts\python.exe" -c "import torch, spandrel, cv2; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| Spandrel:', spandrel.__version__)"
echo.
echo [OK] Ambiente .venv pronto para o DanzudoEnhancer!
pause
exit /b 0
