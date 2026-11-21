"""
데스크톱 앱 모드 런처 (Desktop App Launcher)
- 별도의 콘솔 창 없이 전용 앱 창(독립 윈도우)으로 실행됩니다.
- 창을 닫으면 백그라운드 서버도 자동으로 완전 종료됩니다.
"""
import sys
import os
import time
import socket
import subprocess
import shutil

PORT = 8501
URL = f"http://localhost:{PORT}"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def is_port_open(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(('127.0.0.1', port)) == 0

def find_browser_app_cmd():
    # 1. Microsoft Edge (윈도우 기본 탑재)
    edge_paths = [
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
        r"C:\Windows\SystemApps\Microsoft.MicrosoftEdge_8wekyb3d8bbwe\msedge.exe"
    ]
    for p in edge_paths:
        if os.path.isfile(p):
            return [p, f"--app={URL}", "--window-size=1280,900"]

    # 2. Google Chrome
    chrome_paths = [
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe")
    ]
    for p in chrome_paths:
        if os.path.isfile(p):
            return [p, f"--app={URL}", "--window-size=1280,900"]

    # 3. 대체 fallback (기본 브라우저 일반 창)
    return None

def main():
    os.chdir(SCRIPT_DIR)
    
    # 1. 이미 8501이 돌고 있는지 확인
    server_process = None
    if not is_port_open(PORT):
        # Streamlit 백그라운드 기동
        # CREATE_NO_WINDOW = 0x08000000 (윈도우 콘솔창 완전 숨김)
        creation_flags = 0x08000000 if sys.platform == "win32" else 0
        cmd = [sys.executable, "-m", "streamlit", "run", "app.py", 
               "--server.port", str(PORT), 
               "--server.headless", "true", 
               "--browser.gatherUsageStats", "false"]
        
        server_process = subprocess.Popen(
            cmd,
            cwd=SCRIPT_DIR,
            creationflags=creation_flags,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        
        # 서버 준비 대기 (최대 10초)
        for _ in range(20):
            time.sleep(0.5)
            if is_port_open(PORT):
                break

    # 2. 데스크톱 앱 모드로 브라우저 창 띄우기
    app_cmd = find_browser_app_cmd()
    try:
        if app_cmd:
            # 브라우저 앱 창 띄우고 사용자가 닫을 때까지 대기
            browser_proc = subprocess.Popen(app_cmd)
            browser_proc.wait()
        else:
            import webbrowser
            webbrowser.open(URL)
            # fallback인 경우 1초 대기
            time.sleep(1)
    finally:
        # 3. 사용자가 앱 창을 닫으면 백그라운드 서버도 함께 깔끔하게 자동 종료!
        if server_process:
            try:
                server_process.terminate()
                server_process.wait(timeout=3)
            except Exception:
                server_process.kill()

if __name__ == "__main__":
    main()
