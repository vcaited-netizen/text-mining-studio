@echo off
cd /d "%~dp0"
start "" wscript.exe "%~dp0uninstall_startup.vbs"
exit /b
