@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\streamlit.exe (
  echo First run: installing the required packages. This needs the internet once.
  python -m venv .venv || goto :fail
  .venv\Scripts\python -m pip install -r requirements.txt || goto :fail
)
.venv\Scripts\python -m streamlit run app.py
goto :eof
:fail
echo.
echo Setup failed. Check that Python 3.10 or newer is installed and on PATH.
pause
