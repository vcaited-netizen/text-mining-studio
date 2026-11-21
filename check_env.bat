@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo --- WHERE PYTHON --- > env_info.txt
where python >> env_info.txt 2>&1
echo --- WHERE PY --- >> env_info.txt
where py >> env_info.txt 2>&1
echo --- WHERE STREAMLIT --- >> env_info.txt
where streamlit >> env_info.txt 2>&1
echo --- PATH --- >> env_info.txt
echo %PATH% >> env_info.txt
