@echo off
cd /d "%~dp0"
start "" wscript.exe "%~dp0install_startup.vbs"
exit /b
