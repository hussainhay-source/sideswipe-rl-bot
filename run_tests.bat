@echo off
cd /d "%~dp0goal-scoring-brain"
"%~dp0.venv\Scripts\python.exe" -m pytest
pause
