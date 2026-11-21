@echo off
chcp 65001 > nul
cd /d "%~dp0"

echo ====================================================================
echo   ★ 텍스트 마이닝 스튜디오: 윈도우 자동 실행(상시대기) 등록기 ★
echo ====================================================================
echo.
echo  이 작업을 수행하면:
echo  1. 컴퓨터를 켤 때 백그라운드에서 조용히(검은 창 없이) 자동 대기합니다.
echo  2. 앞으로는 매번 배치 파일(RUN-APP.BAT)을 실행할 필요가 전혀 없습니다!
echo  3. 바탕화면에 생성된 바로가기를 클릭하면 즉시 앱이 열립니다.
echo.

set "STARTUP_DIR=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
set "TARGET_VBS=%~dp0run_background.vbs"
set "SHORTCUT_PATH=%STARTUP_DIR%\TextMiningStudio_AutoStart.lnk"
set "DESKTOP_PATH=%USERPROFILE%\Desktop\텍스트 마이닝 스튜디오.lnk"
set "APP_RUNNER=%~dp0텍스트마이닝스튜디오_실행.vbs"

echo [1/2] 윈도우 시작프로그램에 무소음 대기 서비스 등록 중...
powershell -Command "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut('%SHORTCUT_PATH%'); $s.TargetPath = 'wscript.exe'; $s.Arguments = '\"%TARGET_VBS%\"'; $s.WorkingDirectory = '%~dp0'; $s.Description = 'Text Mining Studio Background Service'; $s.Save()"

echo [2/2] 바탕화면에 원클릭 앱 실행 바로가기 생성 중...
powershell -Command "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut('%DESKTOP_PATH%'); $s.TargetPath = 'wscript.exe'; $s.Arguments = '\"%APP_RUNNER%\"'; $s.WorkingDirectory = '%~dp0'; $s.Description = 'Text Mining Studio'; $s.Save()"

echo.
echo ====================================================================
echo  [완료] 등록이 성공적으로 완료되었습니다!
echo  - 이제 컴퓨터를 껐다 켜도 자동으로 준비됩니다.
echo  - 바탕화면의 [텍스트 마이닝 스튜디오] 바로가기만 누르시면 됩니다.
echo ====================================================================
echo.
pause
