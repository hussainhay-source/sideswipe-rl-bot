@echo off
cd /d "%~dp0goal-scoring-brain"
"%~dp0.venv\Scripts\python.exe" live\launcher.py
if errorlevel 1 pause
