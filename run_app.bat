@echo off
cd /d "%~dp0"
set "USERPROFILE=%~dp0"
title Text Mining Studio

echo ===================================================
echo   Text Mining Studio Server Starting...
echo   URL: http://localhost:8501
echo ===================================================
echo.

set "LOCAL_PY=%LOCALAPPDATA%\Python\bin\python.exe"

if exist "%LOCAL_PY%" (
    "%LOCAL_PY%" -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
    goto end
)

for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python*") do (
    if exist "%%D\python.exe" (
        "%%D\python.exe" -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
        goto end
    )
)

python -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false

:end
pause
