@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
title FPT-VoC AI Launcher

echo ============================================================
echo FPT-VoC AI - IS42A - LOCAL LAUNCHER
echo ============================================================
echo Thu muc dang chay:
echo %CD%
echo.

REM Kiem tra BAT nam cung cap voi app.py va requirements.txt.
if not exist "%~dp0app.py" (
  echo [LOI] Khong tim thay app.py trong thu muc hien tai.
  echo Hay dat run_app.bat cung thu muc voi app.py va requirements.txt.
  echo.
  pause
  exit /b 1
)
if not exist "%~dp0requirements.txt" (
  echo [LOI] Khong tim thay requirements.txt trong thu muc hien tai.
  echo.
  pause
  exit /b 1
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"

REM Neu chua co .venv thi tao moi bang Python da cai tren may.
if not exist "%VENV_PY%" (
  echo [1/5] Chua co moi truong .venv. Dang tao...
  where python >nul 2>nul
  if errorlevel 1 (
    echo [LOI] Khong tim thay lenh python tren Windows.
    echo Hay cai Python 3.10 tro len va chon Add Python to PATH.
    echo.
    pause
    exit /b 1
  )
  python -m venv "%~dp0.venv"
  if errorlevel 1 goto :failed
)

if not exist "%VENV_PY%" (
  echo [LOI] Khong tao duoc Python trong thu muc .venv.
  goto :failed
)

set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="

echo [2/5] Kiem tra Python trong .venv...
"%VENV_PY%" --version
if errorlevel 1 goto :failed
"%VENV_PY%" -c "import sys; print('Python executable:', sys.executable)"
if errorlevel 1 goto :failed

echo.
echo [3/5] Kiem tra pip...
"%VENV_PY%" -m pip --version
if errorlevel 1 (
  echo Pip chua co. Dang cai pip vao .venv...
  "%VENV_PY%" -m ensurepip --upgrade
  if errorlevel 1 goto :failed
)

echo.
echo [4/5] Dong bo thu vien theo requirements.txt...
"%VENV_PY%" -m pip install --disable-pip-version-check -r "%~dp0requirements.txt"
if errorlevel 1 goto :failed

echo.
echo [5/5] Kiem tra Streamlit...
"%VENV_PY%" -c "import streamlit, streamlit.proto; print('Streamlit:', streamlit.__version__); print('Loaded from:', streamlit.__file__)"
if errorlevel 1 (
  echo.
  echo [CANH BAO] Streamlit bi loi import. Dang cai lai Streamlit...
  "%VENV_PY%" -m pip uninstall -y streamlit
  "%VENV_PY%" -m pip install --no-cache-dir --force-reinstall "streamlit>=1.38.0"
  if errorlevel 1 goto :failed
  "%VENV_PY%" -c "import streamlit, streamlit.proto; print('Streamlit:', streamlit.__version__)"
  if errorlevel 1 goto :failed
)

echo.
echo ============================================================
echo FPT-VoC AI dang chay tai http://localhost:8501
echo Giu cua so nay mo trong khi su dung Dashboard.
echo Nhan Ctrl+C de dung ung dung.
echo ============================================================
echo.
"%VENV_PY%" -m streamlit run "%~dp0app.py" --server.address 127.0.0.1 --server.port 8501 --server.headless false --browser.gatherUsageStats false
set "EXITCODE=%ERRORLEVEL%"
echo.
echo Streamlit da dung. Ma thoat: %EXITCODE%
echo Neu co loi, chup lai toan bo thong bao trong cua so nay.
echo.
pause
exit /b %EXITCODE%

:failed
echo.
echo ============================================================
echo [LOI] Khong the khoi dong FPT-VoC AI.
echo Kiem tra thong bao phia tren va gui anh CMD de xu ly.
echo ============================================================
pause
exit /b 1
