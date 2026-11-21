@echo off
chcp 65001 > nul
echo ========================================================
echo   Text Mining Studio 백그라운드 서버를 종료합니다...
echo ========================================================
echo.

for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8501 ^| findstr LISTENING') do (
    echo [안내] 8501 포트 프로세스(PID: %%a)를 안전하게 종료합니다...
    taskkill /f /pid %%a >nul 2>&1
)

echo.
echo [완료] 서버가 성공적으로 종료되었습니다.
echo.
pause
