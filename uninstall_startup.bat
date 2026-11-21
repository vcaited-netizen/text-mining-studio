@echo off
chcp 65001 > nul

echo [안내] 윈도우 시작프로그램 및 바탕화면 바로가기 삭제 중...
set "STARTUP_DIR=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
set "SHORTCUT_PATH=%STARTUP_DIR%\TextMiningStudio_AutoStart.lnk"
set "DESKTOP_PATH=%USERPROFILE%\Desktop\텍스트 마이닝 스튜디오.lnk"

if exist "%SHORTCUT_PATH%" del /f /q "%SHORTCUT_PATH%"
if exist "%DESKTOP_PATH%" del /f /q "%DESKTOP_PATH%"

echo.
echo ====================================================================
echo  [완료] 자동 시작 등록 및 바로가기가 깔끔하게 제거되었습니다.
echo ====================================================================
echo.
pause
