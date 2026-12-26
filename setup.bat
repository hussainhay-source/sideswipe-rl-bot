@echo off
rem Creates .venv and installs everything. Needs Python 3.11 (64-bit).
cd /d "%~dp0"
py -3.11 -m venv .venv || goto :fail
.venv\Scripts\python.exe -m pip install --upgrade pip || goto :fail
.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 || goto :fail
.venv\Scripts\python.exe -m pip install torchvision --index-url https://download.pytorch.org/whl/cu128 || goto :fail
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto :fail
echo.
echo Done. Next: run_tests.bat, launcher.bat or train.bat
pause
exit /b 0
:fail
echo Setup failed - read the message above.
pause
exit /b 1
