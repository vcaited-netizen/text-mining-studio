@echo off
chcp 65001 > nul
cd /d "%~dp0"

:: 1. 백그라운드에서 Streamlit 서버 무소음 실행 (이미 켜져있으면 건너뜀)
netstat -ano | findstr ":8501 " | findstr "LISTENING" > nul
if %errorlevel% neq 0 (
    wscript.exe "%~dp0run_background.vbs"
    timeout /t 2 /nobreak > nul
)

:: 2. 브라우저 앱 모드 (주소창/탭 없는 단독 윈도우 창)로 열기
if exist "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" (
    start "" "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" --app=http://localhost:8501 --window-size=1400,950
    exit /b
)
if exist "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe" (
    start "" "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe" --app=http://localhost:8501 --window-size=1400,950
    exit /b
)
if exist "%ProgramFiles%\Google\Chrome\Application\chrome.exe" (
    start "" "%ProgramFiles%\Google\Chrome\Application\chrome.exe" --app=http://localhost:8501 --window-size=1400,950
    exit /b
)

:: 3. 엣지/크롬이 없으면 기본 브라우저로 열기
start http://localhost:8501
exit /b
