@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo Finding Python... > py_locations.txt

for %%P in (
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python39\python.exe"
    "%ProgramFiles%\Python312\python.exe"
    "%ProgramFiles%\Python311\python.exe"
    "%ProgramFiles%\Python310\python.exe"
    "%ProgramFiles%\Python39\python.exe"
    "%ProgramFiles(x86)%\Python312\python.exe"
    "%ProgramFiles(x86)%\Python311\python.exe"
    "%ProgramFiles(x86)%\Python310\python.exe"
    "%USERPROFILE%\anaconda3\python.exe"
    "%USERPROFILE%\miniconda3\python.exe"
    "%LOCALAPPDATA%\anaconda3\python.exe"
    "%LOCALAPPDATA%\miniconda3\python.exe"
    "%ProgramData%\anaconda3\python.exe"
    "%ProgramData%\miniconda3\python.exe"
    "%LOCALAPPDATA%\Python\bin\python.exe"
    "C:\Python312\python.exe"
    "C:\Python311\python.exe"
    "C:\Python310\python.exe"
    "C:\Python39\python.exe"
) do (
    if exist %%P (
        echo Found: %%P >> py_locations.txt
    )
)

:: dir을 통해 %LOCALAPPDATA% 내의 streamlit.exe나 python.exe 검색
dir /b /s "%LOCALAPPDATA%\Programs\Python\*python.exe" >> py_locations.txt 2>nul
dir /b /s "%LOCALAPPDATA%\Python\*python.exe" >> py_locations.txt 2>nul
dir /b /s "%LOCALAPPDATA%\Programs\Python\*streamlit.exe" >> py_locations.txt 2>nul
dir /b /s "%APPDATA%\Python\*streamlit.exe" >> py_locations.txt 2>nul

echo Done >> py_locations.txt
