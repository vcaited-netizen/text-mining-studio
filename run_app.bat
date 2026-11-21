@echo off
chcp 65001 > nul
cd /d "%~dp0"

cls
echo ====================================================================
echo   ★ Text Mining Studio (한국어 텍스트 분석 플랫폼) 서버 구동기 ★
echo ====================================================================
echo.
echo  [중요 안내]
echo  - 이 검은색 창이 실행되어 있어야 웹사이트가 정상 작동합니다.
echo  - 웹앱을 사용하는 동안에는 절대 이 창을 [닫기(X)] 하지 마시고,
echo    [최소화(ㅡ)] 해 두시기 바랍니다!
echo.
echo  접속 주소: http://localhost:8501
echo ====================================================================
echo.

set "OPTS=--server.port 8501 --browser.gatherUsageStats false"

:: 1. 사용자 PC의 실제 전용 파이썬 최우선 실행
if exist "%LOCALAPPDATA%\Python\bin\python.exe" (
    echo [안내] 전용 Python 환경 감지: %LOCALAPPDATA%\Python\bin\python.exe
    "%LOCALAPPDATA%\Python\bin\python.exe" -m streamlit run app.py %OPTS%
    goto end
)

:: 2. 일반 Program / AppData 파이썬 경로 탐색
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python*") do (
    if exist "%%D\python.exe" (
        echo [안내] 파이썬 발견: %%D\python.exe
        "%%D\python.exe" -m streamlit run app.py %OPTS%
        goto end
    )
)

for /d %%D in ("%ProgramFiles%\Python*") do (
    if exist "%%D\python.exe" (
        echo [안내] 파이썬 발견: %%D\python.exe
        "%%D\python.exe" -m streamlit run app.py %OPTS%
        goto end
    )
)

:: 3. py 런처 및 streamlit 직접 실행
call streamlit run app.py %OPTS%
if %errorlevel% equ 0 goto end

py -3 -m streamlit run app.py %OPTS%
if %errorlevel% equ 0 goto end

:: 4. 기본 python
python -m streamlit run app.py %OPTS%
if %errorlevel% equ 0 goto end

echo.
echo ====================================================================
echo [오류 안내] 서버를 시작하지 못했습니다.
echo ====================================================================
echo.

:end
pause
