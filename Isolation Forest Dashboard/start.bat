@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv || goto fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
echo Open http://127.0.0.1:5000 in your browser.
".venv\Scripts\python.exe" app.py
exit /b
:fail
echo Check that Python 3.12 and the Python Launcher are installed and you have internet access.
pause
